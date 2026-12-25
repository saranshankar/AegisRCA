from ml.train_verifier_lora import parse_label


def test_parse_label_handles_all_three_classes_and_unknown():
    assert parse_label("supported") == "supported"
    assert parse_label("Answer: supported.") == "supported"
    assert parse_label("not_supported") == "not_supported"
    assert parse_label("not supported") == "not_supported"
    assert parse_label("not_enough_information") == "not_enough_information"
    assert parse_label("Not enough information to verify.") == "not_enough_information"
    assert parse_label("maybe something else") == "unknown"
