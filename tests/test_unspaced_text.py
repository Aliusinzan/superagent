"""s40: text written without spaces (Chinese, Japanese, Thai) is typed as text, and LightGBM accepts one-hot
column names that contain JSON characters (found by the p08 floor smoke: Chinese reviews were typed as one
categorical column and the one-hot floor crashed on `text==...,...:...`)."""
import numpy as np
import pandas as pd

from superagent.pipelines import GBDTCore
from superagent.task import _is_text_col, _word_count

REVIEWS = ["这台电脑外观漂亮，散热很好，价格也比较划算，推荐购买。",
           "物流太慢了，客服态度也很差，以后不会再来这家店买东西。",
           "酒店位置不错，房间干净，早餐种类一般，总体还算满意吧。",
           "电池续航不到两个小时，和宣传的完全不一样，非常失望。"]


def _col(values, n=400):
    return pd.Series([f"{values[i % len(values)]}{i}" for i in range(n)], dtype=object)


def test_chinese_reviews_are_text():
    s = _col(REVIEWS)
    assert _word_count(s.head(1)).iloc[0] > 8
    assert _is_text_col(s)


def test_japanese_and_thai_sentences_are_text():
    assert _is_text_col(_col(["今日はとても良い天気ですね、散歩に行きましょう。", "このレストランの料理は本当においしかったです。"]))
    assert _is_text_col(_col(["อาหารร้านนี้อร่อยมากและบริการดีเยี่ยม", "ห้องพักสะอาดแต่ไกลจากสถานีรถไฟ"]))


def test_short_cjk_categories_stay_categorical():
    cities = pd.Series(["北京", "上海", "广州", "深圳", "成都"] * 80, dtype=object)
    assert not _is_text_col(cities)
    names = pd.Series([f"张{chr(0x4e00 + i)}" for i in range(400)], dtype=object)  # two characters, all distinct
    assert not _is_text_col(names)


def test_english_typing_unchanged():
    assert _is_text_col(_col(["the quick brown fox jumps over the lazy dog again and again"]))
    assert not _is_text_col(pd.Series(["red", "green", "blue"] * 100, dtype=object))
    mixed = pd.Series(["这台 laptop 很好 用", "battery 不行"] * 2)
    assert (_word_count(mixed) > 0).all()


def _frame(names, n=120):
    rng = np.random.default_rng(0)
    return pd.DataFrame({c: rng.normal(size=n).astype("float32") for c in names})


def test_lightgbm_json_characters_in_names_renamed():
    names = ["city==New York, NY", "a:b", 'q"x', "k[0]", "{z}"]
    Z = _frame(names)
    y = (Z.iloc[:, 0] > 0).astype(int).to_numpy()
    core = GBDTCore(2, backend="lightgbm", n_estimators=5).fit(Z, y)
    assert core.lgb_renamed
    p = core.predict_proba(Z)
    assert p.shape == (len(Z), 2) and np.allclose(p.sum(1), 1)


def test_lightgbm_clean_names_untouched():
    Z = _frame(["age", "income==high", "x<5"])
    y = (Z.iloc[:, 0] > 0).astype(int).to_numpy()
    core = GBDTCore(2, backend="lightgbm", n_estimators=5).fit(Z, y)
    assert not core.lgb_renamed
    assert list(core.model.feature_name_) == ["age", "income==high", "x<5"]
