"""Surgery outputs carry the processor configs vLLM needs for the architecture."""
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pac", ROOT / "scripts/prepare_arm_checkpoints.py")
pac = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pac)


def test_processor_files_are_copied_and_never_overwritten(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir(); dst.mkdir()
    (src / "processor_config.json").write_text("{}")
    (src / "video_preprocessor_config.json").write_text("{}")
    (dst / "video_preprocessor_config.json").write_text('{"kept": 1}')
    got = pac.copy_processor_files(src, dst)
    assert got == ["processor_config.json"]
    assert (dst / "processor_config.json").exists()
    assert "kept" in (dst / "video_preprocessor_config.json").read_text()
