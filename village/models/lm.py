"""One loaded villager species: 4-bit weights, hooks on every MLP site, the personality bias, generation and
teacher-forced passes. The multi-family counterpart of the Neuron Explorer's runtime.py (same hook point, same dose
unit, same reply-mean capture), with two differences that the village needs:

  - Reading stays on the INPUT of each down projection (the neuron activations, exact). Pushing is done on its
    OUTPUT: pushing neuron n by c is exactly adding c * W_down[:, n] there, so any number of pushed neurons collapse
    into one vector per site. A villager's whole personality is `bias` = {(site, neuron): dose}, held on the GPU as
    one hidden-size vector per site and added on every forward pass. Candidate recipes ride the same path per batch
    row (`pushes`), so a batch can evaluate many recipes at once.
  - The vectors are built by passing the sparse activation vector through the quantized down projection itself, so
    they are exact for the 4-bit weights that actually run (no dequantized copy is kept).

Dose unit (as in the Explorer): dose 1.0 on neuron n moves the residual stream by the block's median residual norm
along that neuron's write direction. `unit[site][n]` is the activation that does it. What sits between the MLP output
and the residual differs per family (see adapters.py); _measure_sites measures it instead of assuming it.

Every pass that runs the model takes `gate`, the scheduler lock shared by all villagers and the orchestrator: only one
model generates at any moment.
"""
import gc
import inspect
import json
import threading
import time

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DynamicCache

from .adapters import FAMILIES, tools_block
from .registry import species

transformers.utils.logging.disable_progress_bar()
transformers.utils.logging.set_verbosity_error()

# the Explorer's reference text: prose, code and speech, for the median residual norm of every block
REFERENCE_TEXT = (
    "The history of the region is long and varied. Farmers settled the river valley first, then traders arrived, "
    "and by the twelfth century the town had a market, a bridge, and a quarrel with its neighbours over tolls. "
    "def merge(a, b):\n    out = []\n    while a and b:\n        out.append(a.pop(0) if a[0] < b[0] else b.pop(0))\n"
    "    return out + a + b\nShe asked me what I thought of the plan, and I told her honestly that it seemed rushed. "
)
TOOL_TEMP, TOOL_TOP_P = 0.6, 0.95   # rule 5: every tool-calling turn samples at these settings
PREFILL_CHUNK = 2048                # tokens per forward pass when a single long prompt is read (see LM._prefill)


def _sample(logits, temp, top_p, gen):
    """Nucleus sampling on float logits [B, V]."""
    p = torch.softmax(logits / temp, -1)
    sp, si = p.sort(-1, descending=True)
    sp = sp.masked_fill(sp.cumsum(-1) - sp > top_p, 0.0)
    pick = torch.multinomial(sp / sp.sum(-1, keepdim=True), 1, generator=gen)
    return si.gather(-1, pick)[:, 0]


def _fast_norms(model):
    """A token costs about a thousand small operations, and on this machine the cost of a token is the count of
    them, not their size. Every family writes its RMS norm as five or six (cast, square, mean, add, root, multiply,
    multiply) and runs it two to seven times a layer: a fifth to a half of a token's time. Each is replaced by the
    same formula on the one built-in operation, in float32 where the original is, the weight applied as there:
      Gemma 4        rms(x.float()) * w                 then back to x's type
      Qwen 3.5       rms(x.float()) * (1 + w)           then back to x's type
      Granite, Mistral (the T5 form)   w * rms(x.float()).to(x's type)
    A norm written any other way is left as it is."""
    import inspect

    import torch.nn.functional as Fn
    for mod in model.modules():
        fwd = getattr(type(mod), "forward", None)
        name = getattr(fwd, "__qualname__", "")
        if not name.endswith("RMSNorm.forward") or "forward" in mod.__dict__:
            continue
        try:
            src = inspect.getsource(fwd)
        except (OSError, TypeError):
            continue
        if name == "Gemma4RMSNorm.forward":
            mod._wf = mod.weight.detach().float() if getattr(mod, "with_scale", True) else None
            mod.forward = (lambda x, m=mod: Fn.rms_norm(x.float(), (x.shape[-1],), m._wf, m.variance_epsilon).type_as(x))
        elif "(1.0 + self.weight.float())" in src and hasattr(mod, "eps"):
            mod._wf = 1.0 + mod.weight.detach().float()
            mod.forward = (lambda x, m=mod: Fn.rms_norm(x.float(), (x.shape[-1],), m._wf, m.eps).type_as(x))
        elif "return self.weight * hidden_states.to(input_dtype)" in src and hasattr(mod, "variance_epsilon"):
            mod.forward = (lambda x, m=mod: m.weight * Fn.rms_norm(x.float(), (x.shape[-1],), None, m.variance_epsilon).to(x.dtype))


class LM:
    _awake = None   # the one villager whose output matrix is on the GPU right now (see _park_vocab)

    def __init__(self, key, gate=None, ctx=8192):
        self.key, self.sp = key, species(key)
        self.fam = FAMILIES[self.sp.family]
        self.gate = gate if gate is not None else threading.RLock()
        self.ctx = ctx
        self.model = self.tok = None
        self.bias = {}             # the personality: {(site, neuron): dose}
        self.bias_on = True
        self._bias_vec = []        # per site: [hidden] in the model's dtype, or None
        self._rowvec = None        # per site: [B, hidden] or None (candidate recipes, one per batch row)
        self._inrows = None        # {site: (index [k], activation values [B, k])}: per-row pushes on the input side
        self._cap_all = None       # {site: (max, argmax, min, argmin)} over tokens while a text is read
        self._cap_from = 0         # ... from this position on
        self._cap_full = None      # {site: [T, inter]} every activation of one row (the neuron viewer)
        self._goff = None          # per site: [hidden] float32 leaf tensors on the autograd path
        self._cap = None           # {"w": [B, T], "acts": [...], "resid": [...]} while capturing reply means
        self._trace = None         # [S, B, inter] last-position activations while generating (the neuron viewer)
        self._norms = None         # per site: residual norms at positions >= 1 (measuring)
        self._quiet = False        # hooks off while a vector is passed through a down projection directly
        self._hooks = []
        self.vram_gb = None        # resident on the GPU, output matrix asleep
        self.head_gb = None        # the output matrix: on the GPU only while this villager is active
        self.load_s = None

    # ---------- loading ----------
    def load(self):
        if self.model is not None:
            return self
        repo, t0 = self.sp.repo, time.time()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        rc = {}
        if self.fam.remote_code:   # code from the model repo runs only at the commit at which it was read
            if not self.sp.revision:
                raise RuntimeError(f"{self.key}: its model code comes from the repo; pin the reviewed revision first")
            rc = {"trust_remote_code": True, "revision": self.sp.revision}
        mk = {}
        if self.fam.remote_code:
            # repo code written for 4.x adds the attention mask to the scores; 5.x builds a boolean mask unless the
            # attention implementation is declared as the eager one
            mk["attn_implementation"] = "eager"
        self.tok = AutoTokenizer.from_pretrained(repo, **rc)
        if self.fam.template_edit:
            old, new = self.fam.template_edit
            if old not in self.tok.chat_template:
                raise RuntimeError(f"{self.key}: the chat template no longer contains {old!r}")
            self.tok.chat_template = self.tok.chat_template.replace(old, new)
        cfg = AutoConfig.from_pretrained(repo, **rc)
        text = getattr(cfg, "text_config", None)   # multimodal checkpoint: build the text-only CausalLM
        cpu = self.fam.cpu_modules
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                                   llm_int8_enable_fp32_cpu_offload=bool(cpu))
        kw = {"key_mapping": self.fam.key_mapping} if self.fam.key_mapping else {}
        loader = AutoModelForCausalLM
        if self.fam.remote_code:
            loader = self._remote_class(cfg, repo)
        m, info = loader.from_pretrained(
            repo, config=text if text is not None else cfg, quantization_config=quant,
            device_map={"": 0, **{name: "cpu" for name in cpu}}, dtype=torch.bfloat16, output_loading_info=True,
            use_kernels=False, **kw, **rc, **mk)
        if self.fam.patch:
            self.fam.patch(m)
        _fast_norms(m)
        if self.fam.head_from_embedding:
            # the output matrix is the embedding table used directly: give it an lm_head of its own on that table
            emb = m.get_input_embeddings()
            head = torch.nn.Linear(emb.weight.shape[1], emb.weight.shape[0], bias=False, device="cuda:0", dtype=emb.weight.dtype)
            head.weight = emb.weight
            m.set_output_embeddings(head)
            info["missing_keys"] = [k for k in info["missing_keys"] if k != "lm_head.weight"]
        for name in cpu:
            self._keep_in_ram(m.get_submodule(name))
        if cpu:
            # a two-device map makes accelerate hook every module and keep a map of tied parameters, which pins a
            # GPU copy of the vocabulary matrix (found as 1.25 GB that _park_vocab could not free on Gemma).
            # Everything but the RAM tables is on one GPU, so none of those hooks is needed.
            from accelerate.hooks import remove_hook_from_module
            remove_hook_from_module(m, recurse=True)
        if info["missing_keys"]:
            raise RuntimeError(f"{self.key}: {len(info['missing_keys'])} weights missing after the text-only load, "
                               f"e.g. {sorted(info['missing_keys'])[:3]}")
        m.requires_grad_(False)
        self.model, self.dev, self.dtype = m.eval(), torch.device("cuda:0"), torch.bfloat16
        self.base = m.base_model
        self.head = m.get_output_embeddings()
        self._park_vocab()
        self.softcap = getattr(m.config, "final_logit_softcapping", None)
        # a block without an MLP (the Mamba and attention blocks of a hybrid stack) has no site
        pairs = [(b, self.fam.site(b)) for b in self.base.layers]
        self.blocks = [b for b, site in pairs if site is not None]
        self.sites = [site for _, site in pairs if site is not None]
        self.S = len(self.sites)
        self.inter, self.hidden = self.sites[0].down.in_features, self.sites[0].down.out_features
        sig = inspect.signature(m.forward).parameters
        self._cache_kw = "cache" if "cache" in sig else "past_key_values"
        self._keep = "logits_to_keep" in sig and not self.fam.head_from_embedding
        for i, (blk, site) in enumerate(zip(self.blocks, self.sites)):
            self._hooks += [site.down.register_forward_pre_hook(self._pre(i)),
                            site.down.register_forward_hook(self._out(i)),
                            blk.register_forward_hook(self._res(i))]
        self._bias_vec = [None] * self.S
        for part in {id(x): x for x in (self.model, self.base)}.values():
            _fast_norms(part)
        self._stops()
        self._measure_sites()
        torch.cuda.synchronize()
        self.vram_gb = (torch.cuda.memory_allocated() - before) / 2 ** 30
        self.load_s = time.time() - t0
        return self

    def _remote_class(self, cfg, repo):
        """The causal-LM class defined in the model's own repo, at the pinned revision, made loadable by this
        transformers: repo code written for 4.x declares tied weights as a list where 5.x expects a mapping (the
        tie itself is then made in load(), see Family.head_from_embedding)."""
        import sys
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        cls = get_class_from_dynamic_module(cfg.auto_map["AutoModelForCausalLM"], repo, revision=self.sp.revision)
        mod = sys.modules[cls.__module__]
        for obj in vars(mod).values():
            if isinstance(obj, type) and isinstance(getattr(obj, "_tied_weights_keys", None), list):
                obj._tied_weights_keys = {}

        def renamed(fn):   # 4.x called the mask builders with input_embeds= and cache_position=
            params = inspect.signature(fn).parameters

            def call(**kw):
                if "input_embeds" in kw and "input_embeds" not in params:
                    kw["inputs_embeds"] = kw.pop("input_embeds")
                mask = fn(**{k: v for k, v in kw.items() if k in params})
                if mask is not None and not mask.is_floating_point():
                    # 5.x returns "may attend" booleans; 4.x code adds the mask to the attention scores
                    x = kw["inputs_embeds"]
                    mask = torch.zeros(mask.shape, dtype=x.dtype, device=mask.device).masked_fill(~mask.bool(), torch.finfo(x.dtype).min)
                return mask
            return call

        for name in ("create_causal_mask", "create_sliding_window_causal_mask"):
            if hasattr(mod, name) and not getattr(getattr(mod, name), "_village_compat", False):
                wrapped = renamed(getattr(mod, name))
                wrapped._village_compat = True
                setattr(mod, name, wrapped)
        return cls

    def _keep_in_ram(self, mod, weight=None):
        """Makes an embedding table a true system-RAM lookup. Loading it with device "cpu" next to a GPU model gives
        accelerate's offload hook, which copies the whole table to the GPU for every forward pass (measured on Gemma
        4 E4B's 5.6 GB table: 1.7 tokens/s and a 8.6 GB peak). Instead the weight is taken out of the hook (or given
        as `weight`) and left on the CPU; token ids go to the CPU, and only the looked-up rows go to the GPU."""
        from accelerate.hooks import remove_hook_from_module
        hook = getattr(mod, "_hf_hook", None)
        for h in getattr(hook, "hooks", [hook]):
            wm = getattr(h, "weights_map", None)
            if wm is not None and weight is None:
                weight = wm["weight"]
        remove_hook_from_module(mod)
        if weight is not None:
            mod.weight = torch.nn.Parameter(weight.to("cpu"), requires_grad=False)
        if hasattr(mod, "scalar_embed_scale"):   # Gemma's scaled embedding: its scale buffer follows the table
            mod.embed_scale = torch.tensor(mod.scalar_embed_scale)
        self._hooks += [mod.register_forward_pre_hook(lambda m, args: (args[0].to("cpu"),)),
                        mod.register_forward_hook(lambda m, args, out: out.to("cuda:0"))]

    # ---------- the vocabulary matrix: in RAM, on the GPU only while this villager is the one generating ----------
    def _park_vocab(self):
        """Every species ties its output matrix (hidden -> vocabulary) to its token embedding table, and bitsandbytes
        leaves it unquantized: 0.5-1.25 GB of bf16 per villager, 5.2 GB for the starting six, a fifth of the card
        for matrices of which only the generating villager's is ever multiplied. Only one model generates at a time
        (rule 3), so each villager's matrix lives in pinned system RAM: token lookups read it there (only the rows
        go to the GPU), and it is copied to the GPU when the villager becomes the active one (_wake).

        Measured before choosing this over a quantized head (qwen-dist / gemma / hermes / smol, 190 positions):
          pinned RAM -> GPU copy     23 / 25 / 15 / 10 ms, exact logits
          NF4 head on the GPU        top-1 token agrees 93% / 96% / 93% / 77%, KL 0.017 / 0.011 / 0.008 / 0.160 nats
          int8 head on the GPU       top-1 token agrees 98% / 99% / 99% / 96%, half the saving
        A 4-bit head changes one token in six to twenty; the swap changes nothing and costs a fortieth of a second."""
        emb, W = self.model.get_input_embeddings(), self.head.weight
        ram = W.detach().to("cpu").pin_memory()
        # the token table is only ever indexed: it stays in RAM whether it is the same matrix (tied, one copy) or
        # its own (untied, as in Granite 4.2, Nanbeige and the Nemotron Llama: a second matrix of the same size)
        tied = emb.weight.data_ptr() == W.data_ptr()
        self._keep_in_ram(emb, ram if tied else emb.weight.detach().to("cpu"))
        self.head.weight = torch.nn.Parameter(ram, requires_grad=False)
        self._vocab_ram, self.head_gb = ram, ram.numel() * ram.element_size() / 2 ** 30
        del W
        gc.collect()
        torch.cuda.empty_cache()

    def _wake(self):
        """Puts this villager's output matrix on the GPU and the previously active villager's back to sleep (its RAM
        copy never left). Called under the gate by every pass that computes logits."""
        cur = LM._awake
        if cur is self:
            return
        if cur is not None and cur.head is not None:
            cur.head.weight = torch.nn.Parameter(cur._vocab_ram, requires_grad=False)
        with torch.inference_mode(False):   # a copy made in inference mode could not enter the gradient path
            self.head.weight = torch.nn.Parameter(self._vocab_ram.to(self.dev), requires_grad=False)
        LM._awake = self

    def unload(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []
        if LM._awake is self:
            LM._awake = None
        self._vocab_ram = None
        self.model = self.base = self.head = self.blocks = self.sites = None
        self._bias_vec, self.unit, self.write_norm, self.gain = [], None, None, None
        gc.collect()
        torch.cuda.empty_cache()

    def _stops(self):
        ids = set()
        gen_cfg = getattr(self.model, "generation_config", None)   # absent on repo code that predates GenerationMixin
        for e in (self.tok.eos_token_id, getattr(gen_cfg, "eos_token_id", None), getattr(self.model.config, "eos_token_id", None)):
            ids.update(e if isinstance(e, (list, tuple)) else [e])
        unk = self.tok.unk_token_id
        for s in self.fam.stops:
            t = self.tok.convert_tokens_to_ids(s)
            if isinstance(t, int) and t >= 0 and t != unk:
                ids.add(t)
        self.stop_ids = {int(i) for i in ids if i is not None}
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else min(self.stop_ids)

    # ---------- hooks ----------
    def _pre(self, i):
        def hook(mod, args):
            if self._quiet:
                return None
            h = args[0]
            c = self._cap
            if c is not None:   # mean over each row's reply positions, reduced on the device
                c["acts"][i] = torch.einsum("btn,bt->bn", h.float(), c["w"])
            if self._trace is not None:
                self._trace[i] = h[:, -1].detach()
            if self._cap_full is not None:
                self._cap_full[i] = h[0].float().cpu()
            if self._cap_all is not None:
                a = h[:, self._cap_from:].float().flatten(0, 1)   # [tokens, inter]
                mx, amx = a.max(0)
                mn, amn = a.min(0)
                self._cap_all[i] = (mx.cpu(), amx.cpu(), mn.cpu(), amn.cpu())
            p = self._inrows
            if p is not None and i in p:   # the Explorer's push: added to the activations, each row its own
                h = h.clone()
                h[:, :, p[i][0]] += p[i][1][:, None, :].to(h.dtype)
                return (h,)
            return None
        return hook

    def _out(self, i):
        def hook(mod, args, out):
            if self._quiet:
                return None
            g = self._goff
            if g is not None:   # autograd path: added in float32 so the gradient is summed over positions in float32
                out = (out.float() + g[i]).to(out.dtype)
            add = self._bias_vec[i] if self.bias_on else None
            rv = self._rowvec
            if rv is not None and rv[i] is not None:
                add = rv[i][:, None, :] if add is None else add + rv[i][:, None, :]
            if add is not None:
                if g is not None:
                    add = add.clone()   # made in inference mode: autograd only takes a copy made outside it
                out = out + add.to(out.dtype)
            return out if (add is not None or g is not None) else None
        return hook

    def _res(self, i):
        def hook(mod, args, out):
            if self._quiet:
                return None
            h = out[0] if isinstance(out, tuple) else out
            c = self._cap
            if c is not None:
                c["resid"][i] = torch.einsum("bth,bt->bh", h.float(), c["w"])
            if self._norms is not None:
                self._norms[i] = h[0, 1:].float().norm(dim=-1)
            return None
        return hook

    # ---------- what a push at each site does to the residual ----------
    def _through(self, i, acts):
        """acts [R, inter] -> the down projection's output [R, hidden] float32, hooks off (exact for the 4-bit
        weights; a bias term, were there one, is subtracted)."""
        down = self.sites[i].down
        self._quiet = True
        try:
            y = down(acts.to(self.dtype)).float()
            if down.bias is not None:
                y = y - down.bias.float()
        finally:
            self._quiet = False
        return y

    def write_dirs(self, i, chunk=4096):
        """Every neuron's write direction in the residual stream at site i, [inter, hidden] float32 on the device:
        its down column times whatever lies between the MLP output and the residual (Granite's multiplier, the
        per-dimension gain of Gemma's post-MLP norm). About 100 MB; callers drop it when done."""
        with self.gate, torch.inference_mode():
            eye = torch.eye(self.inter, device=self.dev, dtype=self.dtype)
            W = torch.cat([self._through(i, eye[lo:lo + chunk]) for lo in range(0, self.inter, chunk)])
            return W * self.gain[i]

    def _measure_sites(self):
        """Per site, on the reference text: the median residual norm leaving the block, the gain between the MLP
        output and the residual, each neuron's write norm, and from those the dose unit."""
        S = self.S
        ids = torch.tensor([self.tok(REFERENCE_TEXT).input_ids], device=self.dev)
        ratios, tmp = {}, []
        for i, site in enumerate(self.sites):
            if site.post is not None:
                # elementwise out / in of the post-MLP norm = its per-dimension gain at each token
                def grab(mod, args, out, i=i):
                    x, y = args[0][0, 1:].float(), out[0, 1:].float()
                    ratios[i] = (y / torch.where(x.abs() < 1e-4, torch.full_like(x, float("nan")), x)).nanmedian(0).values
                tmp.append(site.post.register_forward_hook(grab))
        with self.gate, torch.inference_mode():
            self._norms = [None] * S
            try:
                self.base(input_ids=ids, use_cache=False)
            finally:
                norms, self._norms = self._norms, None
                for h in tmp:
                    h.remove()
            self.resid_p50 = [float(n.median()) for n in norms]
            self.gain = [(ratios[i] if i in ratios else torch.ones(self.hidden, device=self.dev)) * self.sites[i].out_scale
                         for i in range(S)]
            self.write_norm = [self.write_dirs(i).norm(dim=1) for i in range(S)]
            self.unit = [self.resid_p50[i] / self.write_norm[i].clamp(min=1e-8) for i in range(S)]
        normed = [i for i in range(S) if self.sites[i].post is not None]
        if normed:
            self._calibrate(normed)

    def _calibrate(self, sites, size=0.05):
        """Makes a small dose mean what it says where a norm follows the MLP (Gemma). The gain read off the norm on
        the reference text is a median over tokens, and a push through the norm depends on the token: measured on
        Gemma 4 E4B, a nominal push of 0.05 moved the residual by 1.08 to 2.46 times that, depending on the site.
        Here every such site gets one probe (sixteen random neurons, nominal size `size`) on a chat reply, all sites
        in one batch with one site pushed per row, and its gain is corrected by what the probe really moved.
        This fixes the small-push end only: such a site still saturates (bench/steering: near-linear up to a push
        of about 0.2 at a site, 0.3-0.7 of nominal at 1.0), which is what steering.bias.SITE_NORMED is for."""
        head = self.ids_of([{"role": "user", "content": "Hi! How is your morning going?"}])
        reply = self.tok(" Good morning! It is going well, thank you. I slept soundly and I am about to water the garden "
                         "before it gets warm. How about you?", add_special_tokens=False).input_ids
        rng = torch.Generator()
        rng.manual_seed(0)
        pushes = [None]
        for i in sites:
            idx = torch.randperm(self.inter, generator=rng)[:16].tolist()
            p = {(i, n): (1.0 if j % 2 else -1.0) for j, n in enumerate(idx)}
            nominal = self.push_size(p)[i]
            pushes.append({k: d * size / nominal for k, d in p.items()})
        resid = self.forced([(head, reply)] * len(pushes), capture=True, pushes=pushes, want_lp=False)["resid"]
        self.gain_fix = {}
        for r, i in enumerate(sites, start=1):
            f = float((resid[r][i] - resid[0][i]).norm()) / self.resid_p50[i] / size
            if 0.2 < f < 5.0:   # a probe that moved nothing, or wildly, corrects nothing
                self.gain_fix[i] = round(f, 3)
                self.gain[i] = self.gain[i] * f
                self.write_norm[i] = self.write_norm[i] * f
                self.unit[i] = self.unit[i] / f

    # ---------- the personality bias and candidate pushes ----------
    def _site_vecs(self, by_site, B=1):
        """{site: {row: {neuron: dose}}} -> per site [B, hidden] (model dtype) or None: the MLP-output vector that
        pushing those neurons by those doses amounts to."""
        out = [None] * self.S
        for i, rows in by_site.items():
            a = torch.zeros(B, self.inter, device=self.dev)
            for r, d in rows.items():
                idx = torch.tensor(list(d), device=self.dev)
                a[r, idx] = torch.tensor(list(d.values()), device=self.dev) * self.unit[i][idx]
            out[i] = self._through(i, a).to(self.dtype)
        return out

    def set_bias(self, bias):
        """Makes `bias` = {(site, neuron): dose} this villager's personality (replaces the previous one)."""
        self.bias = {(int(s), int(n)): float(d) for (s, n), d in bias.items() if d}
        by = {}
        for (s, n), d in self.bias.items():
            by.setdefault(s, {}).setdefault(0, {})[n] = d
        with self.gate, torch.inference_mode():
            self._bias_vec = [None if v is None else v[0] for v in self._site_vecs(by)]

    def _rows_vec(self, pushes, B):
        by = {}
        for r, p in enumerate(pushes or []):
            for (s, n), d in (p or {}).items():
                if d:
                    by.setdefault(int(s), {}).setdefault(r, {})[int(n)] = float(d)
        return self._site_vecs(by, B) if by else None

    def _rows_in(self, pushes, B):
        """Per-row pushes for the input side: {site: (neuron index [k], activation values [B, k])}, zero where a row
        does not push the neuron (the Explorer's _row_pushes)."""
        by = {}
        for r, p in enumerate(pushes or []):
            for (s, n), d in (p or {}).items():
                if d:
                    by.setdefault(int(s), {}).setdefault(int(n), {})[r] = float(d)
        out = {}
        for s, d in by.items():
            ns = sorted(d)
            idx = torch.tensor(ns, device=self.dev)
            vals = torch.zeros(B, len(ns), device=self.dev)
            for j, n in enumerate(ns):
                for r, dose in d[n].items():
                    vals[r, j] = dose
            out[s] = (idx, vals * self.unit[s][idx])
        return out or None

    def _arm(self, pushes, B, side="out"):
        """Arms per-row pushes for the next forward pass. side "out": each row's pushes as one vector per site on the
        down projection's output (the bias path; what the village uses). side "in": added to the activations on
        its input by the pre-hook, as the Explorer does. The two are the same push (bench/steering has the measured
        agreement per species); "in" costs an index-add per site and row, "out" one matrix product per recipe."""
        self._rowvec = self._inrows = None
        if pushes and any(pushes):
            if side == "in":
                self._inrows = self._rows_in(pushes, B)
            else:
                self._rowvec = self._rows_vec(pushes, B)

    def push_size(self, bias):
        """How far a set of pushes moves the residual at each site, in units of that site's median residual norm:
        the norm of the summed write vector, so neurons that write against each other cancel. [S] floats. The
        small-signal value: on a family with a norm after the MLP (Gemma) a large push moves less than this."""
        return self.bias_vectors(bias).norm(dim=1).tolist()

    def bias_vectors(self, bias):
        """What a set of pushes writes into the residual at each site, in dose units: [S, hidden] float32 on the
        device (each site's summed write vector over that site's median residual norm; zeros where nothing is
        pushed). This is the persona as directions, which is what the shared space encodes."""
        by = {}
        for (s, n), d in bias.items():
            if d:
                by.setdefault(int(s), {}).setdefault(0, {})[int(n)] = float(d)
        out = torch.zeros(self.S, self.hidden, device=self.dev)
        with self.gate, torch.inference_mode():
            for i, v in enumerate(self._site_vecs(by)):
                if v is not None:
                    out[i] = v[0].float() * self.gain[i] / self.resid_p50[i]
        return out

    # ---------- tokens ----------
    def ids_of(self, row, tools=None):
        """A row is a message list (rendered by the species' own chat template, with its generation prompt) or
        ready token ids."""
        if row and isinstance(row[0], int):
            return list(row)
        kw = dict(self.fam.template)
        if self.fam.blank_system and not (row and row[0]["role"] == "system"):
            row = [{"role": "system", "content": ""}] + list(row)
        if self.fam.system_note:   # a mode switch (thinking off), never content: first line of the system message
            note = self.fam.system_note
            if row and row[0]["role"] == "system":
                row = [dict(row[0], content=note + "\n\n" + row[0]["content"])] + list(row[1:])
            else:
                row = [{"role": "system", "content": note}] + list(row)
        if tools and self.fam.tools == "block":   # the tool list as a block at the end of the system message
            block = tools_block(tools)
            if row and row[0]["role"] == "system":
                row = [dict(row[0], content=row[0]["content"] + "\n\n" + block)] + list(row[1:])
            else:
                row = [{"role": "system", "content": block}] + list(row)
        elif tools and self.fam.tools == "system_field":   # Phi-4-mini: a JSON string field of the system message
            js = json.dumps([t["function"] for t in tools], ensure_ascii=False)
            if row and row[0]["role"] == "system":
                row = [dict(row[0], tools=js)] + list(row[1:])
            else:
                row = [{"role": "system", "content": "", "tools": js}] + list(row)
        elif tools:
            kw["tools"] = tools
        enc = self.tok.apply_chat_template(row, add_generation_prompt=True, tokenize=True, **kw)
        ids = list(enc["input_ids"] if hasattr(enc, "keys") else enc)
        return ids

    def render(self, row, tools=None):
        """The exact prompt text a row becomes (debug view, rule checks)."""
        return self.tok.decode(self.ids_of(row, tools), skip_special_tokens=False)

    def _pad_left(self, seqs):
        T = max(map(len, seqs))
        ids = torch.tensor([[self.pad_id] * (T - len(q)) + list(q) for q in seqs], device=self.dev)
        mask = torch.tensor([[0] * (T - len(q)) + [1] * len(q) for q in seqs], device=self.dev)
        return ids, mask

    def _logits(self, h):
        z = self.head(h).float()
        return torch.tanh(z / self.softcap) * self.softcap if self.softcap else z

    def _step(self, ids, mask, cache):
        """One forward with the KV cache: (logits at the last position [B, V] float32, the cache)."""
        kw = {"input_ids": ids, "attention_mask": mask, "use_cache": True}
        if cache is None and self.fam.fresh_cache:
            cache = DynamicCache()
        if cache is not None:
            kw[self._cache_kw] = cache
        if self._keep:
            out = self.model(**kw, logits_to_keep=1)
            logits = out.logits[:, -1].float()
        else:
            out = self.base(**kw)
            logits = self._logits(out.last_hidden_state[:, -1])
        c = getattr(out, "past_key_values", None)
        return logits, c if c is not None else getattr(out, "cache", None)

    def _prefill(self, ids, mask):
        """The prompt's forward pass. A single long prompt (a villager's turn) goes through in pieces of
        PREFILL_CHUNK tokens on the KV cache, so the working memory of a full 8k-token context is that of a 2k one;
        batches (short prompts, offline) go through at once."""
        T = ids.shape[1]
        if ids.shape[0] > 1 or T <= PREFILL_CHUNK:
            return self._step(ids, mask, None)
        logits = cache = None
        for lo in range(0, T, PREFILL_CHUNK):
            hi = min(T, lo + PREFILL_CHUNK)
            logits, cache = self._step(ids[:, lo:hi], mask[:, :hi], cache)
        return logits, cache

    # Rows of a pass are sized to the memory that is free. On Windows a pass that does not fit is not refused: the
    # driver spills into system memory and the pass runs a hundred times slower (the village "hung" three times that
    # way as the world card grew). About 2500 tokens of rows fit in a gigabyte; one gigabyte is left alone.
    TOKENS_PER_GB, KEEP_FREE_GB = 2500, 1.0
    progress = {"done": 0, "of": 0, "at": 0.0}      # the pass running now, for whoever shows progress (any model)

    def _fits(self, batch, tokens):
        if not tokens or not torch.cuda.is_available() or self.dev.type != "cuda":
            return batch
        free = torch.cuda.mem_get_info(self.dev)[0] / 2 ** 30
        if free < 4.0:
            torch.cuda.empty_cache()
            free = torch.cuda.mem_get_info(self.dev)[0] / 2 ** 30
        return max(1, min(batch, int(max(0.4, free - self.KEEP_FREE_GB) * self.TOKENS_PER_GB / tokens)))

    # ---------- unpacked weights while a villager writes ----------
    # A 4-bit layer unpacks its weights inside every multiply. That is the price of every token a villager writes.
    # While one villager is writing its turn, as many of its layers as fit in the free memory are unpacked once and
    # multiplied as ordinary matrices; they are dropped again when the turn is written. Same weights, same result.
    dense_turns = False             # the village turns this on; offline work (seeding, tests) leaves it off
    DENSE_KEEP_GB = 2.5             # memory left alone

    def _dense_on(self):
        import bitsandbytes as bnb
        import torch.nn.functional as Fn
        if getattr(self, "_dense", None):
            return
        self._dense = []
        if not torch.cuda.is_available():
            return
        budget = torch.cuda.mem_get_info(self.dev)[0] + (torch.cuda.memory_reserved(self.dev) - torch.cuda.memory_allocated(self.dev))             - self.DENSE_KEEP_GB * 2 ** 30
        for mod in self.model.modules():
            if not isinstance(mod, bnb.nn.Linear4bit) or mod.weight.device.type != "cuda" or mod.weight.quant_state is None:
                continue
            need = mod.out_features * mod.in_features * 2
            if need > budget:
                continue
            w = bnb.functional.dequantize_4bit(mod.weight.data, mod.weight.quant_state).to(torch.bfloat16)
            if tuple(w.shape) != (mod.out_features, mod.in_features):
                del w
                continue
            mod._dense_w = w
            mod.forward = (lambda x, m=mod: Fn.linear(x.to(m._dense_w.dtype), m._dense_w,
                                                       None if m.bias is None else m.bias.to(m._dense_w.dtype)).to(x.dtype))
            self._dense.append(mod)
            budget -= need

    def _dense_off(self):
        for mod in getattr(self, "_dense", None) or []:
            mod.__dict__.pop("forward", None)
            mod.__dict__.pop("_dense_w", None)
        self._dense = []

    def _chunks(self, n, batch, run, tokens=0):
        """run(lo, hi) over 0..n, as many rows at a time as fit (`tokens`: about how long one row is); a CUDA
        out-of-memory error halves the chunk and runs the same rows again."""
        lo, batch = 0, max(1, int(batch))
        while lo < n:
            try:
                step = self._fits(batch, tokens)
                LM.progress.update(done=lo, of=n, at=time.time())
                run(lo, min(n, lo + step))
                lo += step
                LM.progress.update(done=min(lo, n), of=n, at=time.time())
            except torch.OutOfMemoryError:
                self._rowvec = self._inrows = self._cap = self._trace = self._goff = None
                gc.collect()
                torch.cuda.empty_cache()
                if batch == 1:
                    raise
                batch = max(1, batch // 2)

    # ---------- generation ----------
    def generate(self, rows, max_new=64, sample=None, pushes=None, tools=None, seed=None, batch=32, on_trace=None,
                 side="out"):
        """Replies for any number of rows, each with its own prompt and its own candidate pushes on top of the
        personality bias. sample = (temperature, top_p) or None for greedy. pushes = per row {(site, n): dose}.
        max_new may be a list (each row's own limit). on_trace(step, acts [S, inter]) is called with the first row's
        activations at every generated token (the neuron viewer).
        Returns per row {"text" (special tokens stripped), "raw" (kept: tool-call markers can be special tokens),
        "ids", "done" (ended by itself), "n_prompt"}."""
        n = len(rows)
        out = [None] * n
        limits = list(max_new) if isinstance(max_new, (list, tuple)) else [int(max_new)] * n
        gen = None
        if sample and seed is not None:
            gen = torch.Generator(device=self.dev)
            gen.manual_seed(int(seed))

        def run(lo, hi):
            seqs = [self.ids_of(r, tools) for r in rows[lo:hi]]
            B, lim = hi - lo, limits[lo:hi]
            for q, m in zip(seqs, lim):
                if len(q) + m > self.ctx:
                    raise ValueError(f"{self.key}: prompt of {len(q)} tokens + {m} new exceeds the {self.ctx}-token context")
            with self.gate, torch.inference_mode():
                try:
                    self._wake()
                    self._arm(pushes[lo:hi] if pushes else None, B, side)
                    if on_trace is not None and lo == 0:
                        self._trace = [None] * self.S
                    ids, mask = self._pad_left(seqs)
                    done, got = [False] * B, [[] for _ in range(B)]
                    logits, cache = self._prefill(ids, mask)
                    for step in range(max(lim)):
                        if self._trace is not None:
                            on_trace(step, torch.stack([t[0] for t in self._trace]).float())
                        nxt = _sample(logits, sample[0], sample[1], gen) if sample else logits.argmax(-1)
                        for r, t in enumerate(nxt.tolist()):
                            if not done[r] and len(got[r]) < lim[r]:
                                if t in self.stop_ids:
                                    done[r] = True
                                else:
                                    got[r].append(t)
                        if all(d or len(g) >= m for d, g, m in zip(done, got, lim)):
                            break
                        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], -1)
                        logits, cache = self._step(nxt[:, None], mask, cache)
                finally:
                    self._rowvec = self._inrows = self._trace = None
            for r in range(B):
                out[lo + r] = {"text": self.tok.decode(got[r], skip_special_tokens=True).strip(),
                               "raw": self.tok.decode(got[r], skip_special_tokens=False),
                               "ids": got[r], "done": done[r], "n_prompt": len(seqs[r])}

        dense = LM.dense_turns and n == 1
        try:
            if dense:
                with self.gate:
                    self._dense_on()
            self._chunks(n, batch, run, tokens=(len(self.ids_of(rows[0], tools)) + max(limits)) if n > 1 else 0)
        finally:
            if dense:
                self._dense_off()
        return out

    def next_logits(self, row, pushes=None, inpush=None, tools=None, prefix=""):
        """Logits of the next token after a row (and after `prefix`, text appended to the prompt) [V] float32 (cpu).
        pushes = {(site, n): dose} on the output side; inpush = the same dict on the input side instead."""
        ids = self.ids_of(row, tools)
        if prefix:
            ids = ids + self.tok(prefix, add_special_tokens=False).input_ids
        with self.gate, torch.inference_mode():
            try:
                self._wake()
                self._arm([inpush or pushes], 1, "in" if inpush else "out")
                x = torch.tensor([ids], device=self.dev)
                return self._step(x, torch.ones_like(x), None)[0][0].cpu()
            finally:
                self._rowvec = self._inrows = None

    def next_logprobs(self, row, pushes=None, side="out", tools=None, prefix=""):
        """The Explorer's next_logprobs: log-probabilities of the next token after a row and `prefix`, and the same
        under pushes: (base [V], pushed [V] or None)."""
        base = torch.log_softmax(self.next_logits(row, tools=tools, prefix=prefix), -1)
        if not pushes:
            return base, None
        kw = {"inpush": pushes} if side == "in" else {"pushes": pushes}
        return base, torch.log_softmax(self.next_logits(row, tools=tools, prefix=prefix, **kw), -1)

    # ---------- which neurons fire on a text ----------
    def all_activations(self, ids, skip_first=False):
        """Per site (max, argmax, min, argmin) over tokens for every neuron, on token ids [T] or [B, T]. With
        skip_first, position 0 (the attention sink) is left out. The Explorer's all_activations."""
        x = torch.tensor(ids, device=self.dev)
        with self.gate, torch.inference_mode():
            self._cap_all, self._cap_from = {}, int(skip_first)
            try:
                self.base(input_ids=x if x.dim() == 2 else x[None], use_cache=False)
                return self._cap_all
            finally:
                self._cap_all, self._cap_from = None, 0

    def full_activations(self, ids):
        """Every neuron's activation at every token of one sequence: float32 array [S, T, inter] (the Explorer's
        full_activations; about 1.5 GB of host memory per 1,000 tokens)."""
        with self.gate, torch.inference_mode():
            self._cap_full = {}
            try:
                self.base(input_ids=torch.tensor([list(ids)], device=self.dev), use_cache=False)
                return torch.stack([self._cap_full[i] for i in range(self.S)]).numpy()
            finally:
                self._cap_full = None

    def reply_ids(self, text, limit=None):
        """A reply text as this species' tokens (for teacher forcing: any species can read any text)."""
        ids = self.tok(text, add_special_tokens=False).input_ids
        return (ids[:limit] if limit else ids) or [min(self.stop_ids)]

    def neuron_tokens(self, site, n, k=8):
        """What one neuron writes toward, read straight off the output matrix: the k tokens its write direction raises
        most and the k it lowers most. A direct read-out (no later layer has a say), so it means most for late layers
        and is only a hint for early ones. Returns (raised, lowered) as lists of token strings."""
        with self.gate, torch.inference_mode():
            v = self.write_dirs(site)[n].to(self.dtype)
            self._wake()
            z = self.head(v[None])[0].float()
            show = lambda ids: [self.tok.decode([i]) for i in ids.tolist()]   # noqa: E731
            return show(z.topk(k).indices), show((-z).topk(k).indices)

    # ---------- the one path with gradients ----------
    def grad_lp(self, rows, weights, pushes=None, batch=4, opening=None):
        """The gradient of sum_r weights[r] * (mean log-probability of row r's reply) with respect to a zero offset
        on every site's down-projection output, summed over positions: [S, hidden] float32. rows = [(messages or
        ids, reply ids)]; opening = only the first so many reply tokens count; pushes = one recipe applied in every
        row. Weights are frozen and 4-bit: only the offsets carry gradients.

        This is the Explorer's attribution gradient moved to the output side. Its offset sat on the down
        projection's input, one number per neuron; the chain rule gives that from this one: the gradient for neuron n
        is its down column dotted with the row of this result (see steering.imitate), so the hidden-size gradient
        here is enough for every neuron of the site."""
        G = torch.zeros(self.S, self.hidden, device=self.dev)
        n = len(rows)
        with self.gate, torch.inference_mode(False), torch.enable_grad():
            for lo in range(0, n, batch):
                part = rows[lo:lo + batch]
                heads = [self.ids_of(m) for m, _ in part]
                reps = [list(r)[:opening] if opening else list(r) for _, r in part]
                g = torch.zeros(self.S, self.hidden, device=self.dev, requires_grad=True)
                try:
                    self._wake()
                    with torch.inference_mode():
                        self._arm([pushes] * len(part) if pushes else None, len(part), "out")
                    if self._rowvec is not None:
                        self._rowvec = [None if v is None else v.clone() for v in self._rowvec]
                    self._goff = g
                    ids, mask = self._pad_left([h + r for h, r in zip(heads, reps)])
                    T = ids.shape[1]
                    h = self.base(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
                    loss = 0.0
                    for b, r in enumerate(reps):
                        lq = torch.log_softmax(self._logits(h[b, T - len(r) - 1:T - 1]), -1)
                        loss = loss + float(weights[lo + b]) * lq.gather(1, torch.tensor(r, device=self.dev)[:, None]).mean()
                    G += torch.autograd.grad(loss, g)[0].detach()
                finally:
                    self._goff = self._rowvec = self._inrows = None
        return G

    def raw_dirs(self, i, chunk=4096):
        """Every neuron's down column at site i as it is added to the MLP output, [inter, hidden] float32 (write_dirs
        without what lies between the MLP output and the residual)."""
        with self.gate, torch.inference_mode():
            eye = torch.eye(self.inter, device=self.dev, dtype=self.dtype)
            return torch.cat([self._through(i, eye[lo:lo + chunk]) for lo in range(0, self.inter, chunk)])

    # ---------- teacher-forced passes ----------
    def forced(self, rows, capture=False, pushes=None, batch=16, want_lp=True, side="out"):
        """A teacher-forced pass over rows = [(messages or ids, reply ids)], no generation. Per row:
          "lp"     mean log-probability of the reply's tokens (with one push per batch row: the Explorer's
                   _batch_logp)
          "acts"   with capture: mean over the reply's positions of every neuron's activation [S, inter]
          "resid"  with capture: mean over the reply's positions of every block's output residual [S, hidden]
        (float32 on the device; [S, T, inter] never leaves the hook)."""
        n = len(rows)
        res = {"lp": [None] * n}
        if capture:
            res["acts"], res["resid"] = [None] * n, [None] * n

        def run(lo, hi):
            heads = [self.ids_of(m) for m, _ in rows[lo:hi]]
            reps = [list(r) for _, r in rows[lo:hi]]
            B = hi - lo
            with self.gate, torch.inference_mode():
                try:
                    self._arm(pushes[lo:hi] if pushes else None, B, side)
                    ids, mask = self._pad_left([h + r for h, r in zip(heads, reps)])
                    T = ids.shape[1]
                    if capture:
                        w = torch.zeros(B, T, device=self.dev)
                        for b, r in enumerate(reps):
                            w[b, T - len(r):] = 1.0 / len(r)
                        self._cap = {"w": w, "acts": [None] * self.S, "resid": [None] * self.S}
                    h = self.base(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
                    if capture:
                        acts, rs = torch.stack(self._cap["acts"], 1), torch.stack(self._cap["resid"], 1)
                        for b in range(B):
                            res["acts"][lo + b], res["resid"][lo + b] = acts[b], rs[b]
                    if want_lp:
                        self._wake()
                        for b, r in enumerate(reps):   # row by row: vocabularies are up to 262k wide
                            lq = torch.log_softmax(self._logits(h[b, T - len(r) - 1:T - 1]), -1)
                            res["lp"][lo + b] = float(lq.gather(1, torch.tensor(r, device=self.dev)[:, None]).mean())
                finally:
                    self._rowvec = self._inrows = self._cap = None

        self._chunks(n, batch, run, tokens=(len(self.ids_of(rows[0][0])) + len(rows[0][1])) if n > 1 else 0)
        return res
