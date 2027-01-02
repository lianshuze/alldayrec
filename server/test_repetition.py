import pytest

from alldayrec.openai_asr import parse, trim_repetition_loop
from alldayrec.segmenter import SR


@pytest.mark.parametrize("text", ["好好好", "对对对", "谢谢", "看看", "哈哈", "好好好好好", "2022", "10000",
                                  "10000000", "202220222022", "go go", "然后然后然后我停了", "abcabc", ""])
def test_normal(text):
    assert trim_repetition_loop(text) == text


@pytest.mark.parametrize("text,expected", [
    ("开始啊啊啊啊啊啊", "开始啊"), ("noooooo!", "no!"), ("然后" * 4, "然后"),
    ("接着开会，开会，开会。", "接着开会。"), ("我说谢谢" + "好吧" * 3, "我说谢谢好吧"),
    ("the same thing the same thing the same thing", "the same thing"),
    ("yes, yes, yes!", "yes!"), ("test " + "one two three four five six " * 3, "test one two three four five six "),
    ("开始" + "一二三四五六七八九十甲乙丙丁戊己" * 3, "开始一二三四五六七八九十甲乙丙丁戊己"),
])
def test_suffix(text, expected):
    assert trim_repetition_loop(text) == expected


def test_batch_text_and_timestamps():
    raw = "language Chinese<asr_text>" + "然后" * 4
    assert parse({"text": raw}, 0, SR, "none")[0]["text"] == "然后"
    segment = dict(start=0, end=1, text=raw)
    rows = parse({"segments": [segment], "words": [dict(word="然后", start=i/4, end=(i+1)/4)
                                                  for i in range(4)]}, 0, SR, "auto")
    assert rows[0]["text"] == "然后" and not rows[0].get("words")
