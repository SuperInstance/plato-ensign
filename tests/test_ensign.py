"""Tests for the PLATO ensign pipeline - export, load and distillation."""
import importlib.util
import json
import os

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(REPO_ROOT, "src")


def _load(module_name, filename):
    """Load a sibling module by path so the test works under any import mode."""
    path = os.path.join(SRC_DIR, filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ensign_loader = _load("plato_ensign_loader", "ensign_loader.py")
export_pipeline = _load("plato_ensign_export_pipeline", "export_pipeline.py")
room_trainer = _load("plato_ensign_room_trainer", "room_trainer.py")


def _tile(state="s1", action="raise", reward=1.0):
    return {"state_hash": state, "action": action, "outcome": "ok", "reward": reward}


@pytest.fixture
def ensign_dir(tmp_path):
    d = tmp_path / "ensigns"
    d.mkdir()
    return d


@pytest.fixture
def room_dir(ensign_dir):
    room = ensign_dir / "poker-room"
    room.mkdir()
    return room


class TestEnsignLoader:
    def test_empty_directory_lists_nothing(self, ensign_dir):
        loader = ensign_loader.EnsignLoader(str(ensign_dir))
        assert loader.list_ensigns() == {}

    def test_rooms_with_metadata_are_listed(self, room_dir):
        (room_dir / "metadata.json").write_text(json.dumps({"tile_count": 3}))
        loader = ensign_loader.EnsignLoader(str(room_dir.parent))
        assert loader.list_ensigns() == {"poker-room": {"tile_count": 3}}

    def test_rooms_without_metadata_are_ignored(self, room_dir):
        loader = ensign_loader.EnsignLoader(str(room_dir.parent))
        assert loader.list_ensigns() == {}

    def test_unknown_room_raises(self, ensign_dir):
        loader = ensign_loader.EnsignLoader(str(ensign_dir))
        with pytest.raises(FileNotFoundError):
            loader.load("nope")

    def test_lora_room_loads_in_lora_mode(self, room_dir):
        (room_dir / "lora").mkdir()
        (room_dir / "lora" / "adapter_config.json").write_text("{}")
        loader = ensign_loader.EnsignLoader(str(room_dir.parent))
        ensign = loader.load("poker-room")
        assert ensign.mode == "lora"
        assert ensign.room_id == "poker-room"

    def test_gguf_room_loads_in_gguf_mode(self, room_dir):
        (room_dir / "model.gguf").write_bytes(b"\x00")
        loader = ensign_loader.EnsignLoader(str(room_dir.parent))
        assert loader.load("poker-room").mode == "gguf"

    def test_interpreter_room_loads_in_interpreter_mode(self, room_dir):
        (room_dir / "interpreter.gguf").write_bytes(b"\x00")
        loader = ensign_loader.EnsignLoader(str(room_dir.parent))
        assert loader.load("poker-room").mode == "interpreter"

    def test_auto_prefers_lora(self, room_dir):
        (room_dir / "lora").mkdir()
        (room_dir / "lora" / "adapter_config.json").write_text("{}")
        (room_dir / "model.gguf").write_bytes(b"\x00")
        loader = ensign_loader.EnsignLoader(str(room_dir.parent))
        assert loader.load("poker-room").mode == "lora"

    def test_requesting_an_unavailable_mode_raises(self, room_dir):
        loader = ensign_loader.EnsignLoader(str(room_dir.parent))
        with pytest.raises(FileNotFoundError):
            loader.load("poker-room", mode="lora")

    def test_room_without_any_mode_raises(self, room_dir):
        loader = ensign_loader.EnsignLoader(str(room_dir.parent))
        with pytest.raises(ValueError):
            loader.load("poker-room")

    def test_infer_reports_the_room_and_mode(self, room_dir):
        (room_dir / "interpreter.gguf").write_bytes(b"\x00")
        loader = ensign_loader.EnsignLoader(str(room_dir.parent))
        ensign = loader.load("poker-room")
        assert ensign.infer("hello") == "[ensign:poker-room:interpreter] hello"

    def test_unload_clears_the_model(self, room_dir):
        (room_dir / "interpreter.gguf").write_bytes(b"\x00")
        loader = ensign_loader.EnsignLoader(str(room_dir.parent))
        ensign = loader.load("poker-room")
        ensign.load_model()
        ensign.unload()
        assert ensign._model is None

    def test_repr_mentions_the_room(self, room_dir):
        (room_dir / "interpreter.gguf").write_bytes(b"\x00")
        loader = ensign_loader.EnsignLoader(str(room_dir.parent))
        assert "poker-room" in repr(loader.load("poker-room"))


class TestEnsignExporter:
    def test_export_writes_the_expected_files(self, ensign_dir):
        exporter = export_pipeline.EnsignExporter(str(ensign_dir))
        path = exporter.export_room("poker-room", [_tile()])
        for name in ("metadata.json", "dataset.json", "sentiment.json",
                     "jepa_context.json", "manifest.json"):
            assert (path / name).exists()

    def test_metadata_records_the_room_and_tile_count(self, ensign_dir):
        exporter = export_pipeline.EnsignExporter(str(ensign_dir))
        path = exporter.export_room("poker-room", [_tile(), _tile("s2")])
        metadata = json.loads((path / "metadata.json").read_text())
        assert metadata["room_id"] == "poker-room"
        assert metadata["tile_count"] == 2

    def test_negative_reward_tiles_are_not_training_data(self, ensign_dir):
        exporter = export_pipeline.EnsignExporter(str(ensign_dir))
        path = exporter.export_room("poker-room", [_tile(reward=1.0), _tile("s2", reward=-1.0)])
        dataset = json.loads((path / "dataset.json").read_text())
        assert len(dataset) == 1
        assert dataset[0]["signal"] == "positive"

    def test_neutral_tiles_are_kept(self, ensign_dir):
        exporter = export_pipeline.EnsignExporter(str(ensign_dir))
        path = exporter.export_room("poker-room", [_tile(reward=0.0)])
        dataset = json.loads((path / "dataset.json").read_text())
        assert dataset[0]["signal"] == "neutral"

    def test_simple_room_becomes_an_interpreter_ensign(self, ensign_dir):
        exporter = export_pipeline.EnsignExporter(str(ensign_dir))
        path = exporter.export_room("small", [_tile()])
        metadata = json.loads((path / "metadata.json").read_text())
        assert metadata["ensign_type"] == "interpreter"

    def test_busy_room_becomes_a_lora_ensign(self, ensign_dir):
        exporter = export_pipeline.EnsignExporter(str(ensign_dir))
        tiles = [_tile(f"s{i}", f"a{i % 25}") for i in range(600)]
        path = exporter.export_room("big", tiles)
        metadata = json.loads((path / "metadata.json").read_text())
        assert metadata["ensign_type"] == "lora"

    def test_medium_room_becomes_a_tiny_gguf_ensign(self, ensign_dir):
        exporter = export_pipeline.EnsignExporter(str(ensign_dir))
        tiles = [_tile(f"s{i}") for i in range(80)]
        path = exporter.export_room("medium", tiles)
        metadata = json.loads((path / "metadata.json").read_text())
        assert metadata["ensign_type"] == "tiny_gguf"

    def test_manifest_lists_the_exported_files(self, ensign_dir):
        exporter = export_pipeline.EnsignExporter(str(ensign_dir))
        path = exporter.export_room("poker-room", [_tile()])
        manifest = json.loads((path / "manifest.json").read_text())
        assert manifest["room_id"] == "poker-room"
        assert manifest["files"]["metadata"] == "metadata.json"

    def test_sentiment_of_an_empty_room_is_zero(self, ensign_dir):
        exporter = export_pipeline.EnsignExporter(str(ensign_dir))
        sentiment = exporter._compute_sentiment([])
        assert sentiment["energy"] == 0
        assert sentiment["confidence"] == 0

    def test_sentiment_counts_positive_tiles(self, ensign_dir):
        exporter = export_pipeline.EnsignExporter(str(ensign_dir))
        sentiment = exporter._compute_sentiment([_tile(reward=1.0), _tile("s2", reward=1.0)])
        assert sentiment["confidence"] == 1.0
        assert sentiment["tile_count"] == 2

    def test_jepa_context_has_six_dimensions(self, ensign_dir):
        exporter = export_pipeline.EnsignExporter(str(ensign_dir))
        vector = exporter._compute_jepa_context([_tile()])
        assert len(vector) == 6

    def test_exports_can_be_listed(self, ensign_dir):
        exporter = export_pipeline.EnsignExporter(str(ensign_dir))
        exporter.export_room("poker-room", [_tile()])
        assert "poker-room" in exporter.list_exports()

    def test_packaging_creates_an_archive(self, ensign_dir, tmp_path):
        exporter = export_pipeline.EnsignExporter(str(ensign_dir))
        exporter.export_room("poker-room", [_tile()])
        archive = exporter.pack_for_deployment("poker-room", str(tmp_path / "out.tar.gz"))
        assert archive.exists()
        assert archive.stat().st_size > 0

    def test_packaging_an_unknown_room_raises(self, ensign_dir, tmp_path):
        exporter = export_pipeline.EnsignExporter(str(ensign_dir))
        with pytest.raises(FileNotFoundError):
            exporter.pack_for_deployment("nope", str(tmp_path / "out.tar.gz"))


class TestFleetDistributor:
    def test_ship_to_fleet_reports_the_protocol(self, tmp_path):
        distributor = export_pipeline.FleetDistributor()
        result = distributor.ship_to_fleet(tmp_path / "poker-room")
        assert result["room_id"] == "poker-room"
        assert result["protocol"] == "git_push"

    def test_deploy_to_edge_reports_the_protocol(self):
        distributor = export_pipeline.FleetDistributor()
        result = distributor.deploy_to_edge("poker-room")
        assert result["target"] == "jetson"
        assert "EnsignLoader.load()" in result["protocol"]


class TestTileBuffer:
    def test_a_tile_is_written_to_disk(self, tmp_path):
        buffer = room_trainer.TileBuffer("poker-room", str(tmp_path / "buffers"))
        buffer.add_tile({"state": "s", "action": "raise"})
        assert buffer.count_tiles() == 1

    def test_tiles_added_in_the_same_millisecond_are_all_kept(self, tmp_path):
        buffer = room_trainer.TileBuffer("poker-room", str(tmp_path / "buffers"))
        for i in range(5):
            buffer.add_tile({"state": f"s{i}", "action": "raise"})
        assert buffer.count_tiles() == 5

    def test_loaded_tiles_keep_their_payload(self, tmp_path):
        buffer = room_trainer.TileBuffer("poker-room", str(tmp_path / "buffers"))
        buffer.add_tile({"state": "s", "action": "raise"}, training_signal="positive")
        tiles = buffer.load_tiles()
        assert len(tiles) == 1
        assert tiles[0]["interaction"]["action"] == "raise"
        assert tiles[0]["training_signal"] == "positive"

    def test_dataset_contains_instruction_response_pairs(self, tmp_path):
        buffer = room_trainer.TileBuffer("poker-room", str(tmp_path / "buffers"))
        buffer.add_tile({"state": "s", "action": "raise"}, training_signal="positive")
        dataset = buffer.to_dataset()
        assert len(dataset) == 1
        assert dataset[0]["response"] == "raise"
        assert dataset[0]["signal"] == 1.0

    def test_interactions_without_state_are_not_training_data(self, tmp_path):
        buffer = room_trainer.TileBuffer("poker-room", str(tmp_path / "buffers"))
        buffer.add_tile({"action": "raise"})
        assert buffer.to_dataset() == []

    def test_distillation_needs_enough_tiles(self, tmp_path):
        buffer = room_trainer.TileBuffer("poker-room", str(tmp_path / "buffers"))
        buffer.add_tile({"state": "s", "action": "raise"})
        assert buffer.should_distill(threshold=2) is False
        buffer.add_tile({"state": "s2", "action": "fold"})
        assert buffer.should_distill(threshold=2) is True


class TestRoomTrainer:
    def test_status_reports_the_room_state(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        trainer = room_trainer.RoomTrainer("poker-room", output_dir=str(tmp_path / "ensigns"))
        status = trainer.get_status()
        assert status["room_id"] == "poker-room"
        assert status["tile_count"] == 0
        assert status["ready_to_distill"] is False

    def test_status_counts_the_accumulated_tiles(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        trainer = room_trainer.RoomTrainer("poker-room", output_dir=str(tmp_path / "ensigns"))
        trainer.tile_buffer.add_tile({"state": "s", "action": "raise"})
        assert trainer.get_status()["tile_count"] == 1

    def test_tiny_distillation_writes_metadata(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        trainer = room_trainer.RoomTrainer("poker-room", output_dir=str(tmp_path / "ensigns"))
        trainer.train_tiny()
        metadata = json.loads((trainer.output_dir / "metadata.json").read_text())
        assert metadata["room_id"] == "poker-room"
        assert metadata["status"] == "distillation_pending"
