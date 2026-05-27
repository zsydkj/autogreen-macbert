from autogreen.data.preprocess import green_theme_screen, split_sentences


def test_split_sentences():
    text = "公司推进绿色制造。公司完成节能改造，并降低碳排放。"
    sents = split_sentences(text)
    assert len(sents) == 2


def test_green_theme_screen():
    terms = ["绿色制造", "节能", "碳排放"]
    assert green_theme_screen("公司完成节能改造并降低碳排放。", terms, min_hits=2)
    assert not green_theme_screen("公司完成道路建设项目。", terms, min_hits=2)
