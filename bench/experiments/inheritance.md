# Inheritance: how often the blind judge picks each parent

Per birth, the share of the child's thirty probe replies judged to sound most like parent A, parent B or the plain child species. A child passes with both parents at 25% or more, the plain species at 40% or less, and healthy language. Control: a five-way line-up, where the judge chooses among both parents, two villagers who are not the child's parents, and the plain species.

| parents | species | mode | A | B | plain | held-out A/B/plain | five-way line-up | passed | s |
|---|---|---|---|---|---|---|---|---|---|
| Gruff x Lull | ministral x qwen-agent -> granite41 | both | 20% | 23% | 57% | 17%/50%/33% | parents 13%+0%, unrelated 0%+27% (Mim, Pip), plain 60% | no | 615.2 |
| Gruff x Lull | ministral x qwen-agent -> granite41 | nature | 20% | 7% | 73% | 17%/17%/67% | parents 13%+0%, unrelated 13%+30% (Mim, Pip), plain 43% | no | 28.0 |
| Gruff x Lull | ministral x qwen-agent -> granite41 | nurture | 0% | 0% | 100% | 0%/0%/100% | parents 0%+0%, unrelated 0%+3% (Mim, Pip), plain 97% | no | 290.5 |
| Gruff x Lull | ministral x qwen-agent -> ministral | both | 33% | 53% | 13% | 17%/50%/33% | parents 47%+33%, unrelated 13%+0% (Mim, Pip), plain 7% | yes | 165.5 |
| Gruff x Lull | ministral x qwen-agent -> ministral | nature | 60% | 37% | 3% | 67%/33%/0% | parents 70%+10%, unrelated 13%+0% (Mim, Pip), plain 7% | yes | 59.7 |
| Gruff x Lull | ministral x qwen-agent -> ministral | nurture | 40% | 33% | 27% | 67%/17%/17% | parents 53%+10%, unrelated 3%+3% (Mim, Pip), plain 30% | yes | 125.1 |
| Mim x Gruff | bolt x ministral -> granite41 | both | 7% | 13% | 80% | 0%/17%/83% | parents 7%+0%, unrelated 7%+10% (Lull, Pip), plain 77% | no | 462.5 |
| Mim x Gruff | bolt x ministral -> granite41 | nature | 47% | 7% | 47% | 67%/17%/17% | parents 53%+3%, unrelated 7%+17% (Lull, Pip), plain 20% | no | 26.2 |
| Mim x Lull | bolt x qwen-agent -> bolt | both | 27% | 33% | 40% | 0%/0%/100% | parents 23%+27%, unrelated 0%+10% (Gruff, Pip), plain 40% | yes | 134.0 |
| Mim x Lull | bolt x qwen-agent -> bolt | nature | 17% | 47% | 37% | 0%/67%/33% | parents 10%+27%, unrelated 7%+17% (Gruff, Pip), plain 40% | no | 56.1 |
| Mim x Lull | bolt x qwen-agent -> bolt | nurture | 10% | 10% | 80% | 17%/0%/83% | parents 3%+7%, unrelated 3%+20% (Gruff, Pip), plain 67% | no | 422.0 |
| Rook x Lull | qwen-agent x qwen-agent -> qwen-agent | both | 30% | 47% | 23% | 50%/33%/17% | parents 20%+43%, unrelated 3%+10% (Mim, Pip), plain 23% | yes | 98.3 |
| Rook x Lull | qwen-agent x qwen-agent -> qwen-agent | nature | 23% | 67% | 10% | 17%/67%/17% | parents 17%+60%, unrelated 3%+10% (Mim, Pip), plain 10% | no | 69.9 |
| Tink x Lull | granite41 x qwen-agent -> qwen-agent | both | 43% | 47% | 10% | 50%/50%/0% | parents 30%+33%, unrelated 13%+3% (Gruff, Mim), plain 20% | yes | 96.8 |
| Tink x Lull | granite41 x qwen-agent -> qwen-agent | nature | 50% | 40% | 10% | 50%/50%/0% | parents 33%+30%, unrelated 10%+3% (Gruff, Mim), plain 23% | yes | 105.5 |
| Tink x Lull | granite41 x qwen-agent -> qwen-agent | nurture | 0% | 3% | 97% | 0%/0%/100% | parents 0%+0%, unrelated 0%+0% (Gruff, Mim), plain 100% | no | 519.3 |

| mode | births | passed | parent A | parent B | weaker parent | plain | line-up: the two parents | line-up: the two unrelated | cross-species passed |
|---|---|---|---|---|---|---|---|---|---|
| nature | 6 | 2 | 36% | 34% | 22% | 30% | 54% | 22% | 2/5 |
| nurture | 4 | 1 | 12% | 12% | 11% | 76% | 18% | 8% | 1/4 |
| both | 6 | 4 | 27% | 36% | 27% | 37% | 46% | 16% | 3/5 |
