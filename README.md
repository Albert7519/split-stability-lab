# Model selection stability

**Would you pick the same model with a different split?** [Try the interactive experiment](https://albert7519.github.io/projects/model-selection/).

Four classifiers compete on 480 simulated observations. Repeating three-fold validation over 12 partitions put the RBF SVM first ten times and Extra Trees first twice. This is a measure of sensitivity on one dataset. The twelve partitions reuse the observations and cannot be treated as independent trials.

## How much do four more partitions buy?

On task 30032 the first partition chose an RBF SVM. Averaging five partitions chose Extra Trees and raised held-out average precision from 0.7281 to 0.8028. Task 30010 went the other way. Moving from a random forest to Extra Trees cost 0.0124 AP. Both examples were picked after looking at the results. The full comparison follows.

For each of **32** new synthetic tasks, a single generator call makes 960 observations. A seeded random permutation reserves 480 for final scoring. All preprocessing stays inside the fitting pipeline. Four fixed classifier configurations compete on the other 480. The first rule chooses by one three-fold mean. The second averages five such means, including the first. The five-fold repetition here refers to five *partitions*, each with three folds.

| Rule | Candidate fits for selection | Mean AP on untouched half |
| --- | ---: | ---: |
| Fixed RBF SVM | 0 | 0.80282 |
| One partition | 12 | 0.80333 |
| Five partitions | 60 | 0.80859 |

The counts exclude refits and internal probability calibration. Extra partitions change eight decisions, with six gains and two losses. The paired difference is **+0.00526 ± 0.00303** (one standard error across 32 tasks). A rough two-standard-error interval includes zero. The two largest gains contribute over three quarters of the net change. Both are informative when deciding how much evidence this improvement deserves.

The first-place classifier varies somewhere among the five partitions on 18 tasks. That count exceeds the eight changed final decisions because the repeat rule averages scores. It does not take a majority vote. The fixed SVM baseline was informed by the original pilot and receives no tuning on the new held-out halves.

Inspect [all decisions, folds and test scores](paired.json) or [rerun the comparison](paired.py) with `python paired.py`. Seeds 30001–30032 vary the generated problem as well as the observations. This estimates differences across this generator. Results need not transfer to a particular dataset. The [nested evaluation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html) below answers a separate question on the original sample.

## Two complementary checks

1. **Rank sensitivity** holds data and hyperparameters constant. Vary the stratified split from 100 through 111. All candidates in a run see the same folds. The score is the mean of fold average precision (AP).
2. **Nested validation** selects anew inside each of five outer training sets. The winning candidate is refitted before predicting that fold’s held-out examples. Pooled AP was **0.7874** with 36.0% positive labels. This evaluates the procedure. It stays fixed when you move the sensitivity slider.

[experiment.py](experiment.py) generates independent examples with missing features, and fits imputation and scaling inside each training partition. [results.json](results.json) holds the score tables. The test suite checks fold separation, score reproducibility and the size of each inner search.

## Run locally

Use Python 3.12 in a clean environment. The browser view in [index.html](index.html) runs offline without a server.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py
python bundle.py
```

The experiment uses synthetic inputs exclusively. This portfolio implementation, its tests and its interactive view were developed with AI assistance.

中文 · 固定合成样本和模型参数，改变数据划分，观察模型排序。再用独立的嵌套交叉验证检验选择流程。
