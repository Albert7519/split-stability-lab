# Model selection stability

**Would you pick the same model with a different split?** [Try the interactive experiment](https://albert7519.github.io/projects/model-selection/).

Four classifiers compete on 480 simulated observations. Repeating three-fold validation over 12 partitions put the RBF SVM first ten times and Extra Trees first twice. This is a measure of sensitivity on one dataset. The twelve partitions reuse the observations and cannot be treated as independent trials.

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
