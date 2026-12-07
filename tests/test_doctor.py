from ownai.doctor import collect_report


def test_environment_report_has_expected_sections():
    report = collect_report()

    assert report["ownai_version"] == "0.1.0"
    assert {"python", "platform", "memory", "pytorch"} <= set(report)
    assert isinstance(report["python"]["version"], str)
    assert isinstance(report["platform"]["machine"], str)
    assert isinstance(report["pytorch"]["available"], bool)


def test_memory_report_is_optional_and_well_formed():
    memory = collect_report()["memory"]

    if memory is not None:
        assert memory["total_mib"] > 0
        if "available_mib" in memory:
            assert memory["available_mib"] >= 0
