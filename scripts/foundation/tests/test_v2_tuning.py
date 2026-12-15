"""Registered tuning of protocol v2: grid file -> lean runs (validation only) -> table -> selection."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from fedrec_foundation.v2.testing import publish_synthetic_bundle  # noqa: E402
from thesis.v2_tuning import (  # noqa: E402
    collect, edge_flags, extend_grid, dump_grid, load_grid, main, paired_difference, point_command, run_grid, select,
)


def _grid(tmp_path: Path, **changes) -> Path:
    bundle = tmp_path / "bundle"
    if not bundle.exists():
        publish_synthetic_bundle(bundle, num_users=16, num_items=40)
    grid = {
        "name": "toy tuning", "seed": 7, "rounds": 2, "fraction_train": 0.5, "eval_every": 1,
        "bundle": str(bundle), "unpinned": True,
        "edge_rule": {"axis": "lr", "factor": 4.0},
        "configurations": {
            "personalized": {
                "method": "personalized", "fixed": {"embedding_dim": 8},
                "id_format": "k{local_epochs}_lr{lr:g}_{item_aggregation}",
                "points": [
                    {"id": "k1_lr0.005_mean", "set": {"local_epochs": 1, "lr": 0.005}, "item_aggregation": "mean"},
                    {"id": "k2_lr0.05_rowwise", "set": {"local_epochs": 2, "lr": 0.05}, "item_aggregation": "rowwise"},
                ],
            },
            "pfedrec": {
                "method": "pfedrec", "fixed": {"latent_dim": 8},
                "id_format": "k{local_epochs}_lr{lr:g}_eta{lr_eta:g}",
                "points": [
                    {"id": "k1_lr0.1_eta80", "set": {"local_epochs": 1, "lr": 0.1, "lr_eta": 80}, "item_aggregation": "mean"},
                    {"id": "k1_lr0.4_eta20", "set": {"local_epochs": 1, "lr": 0.4, "lr_eta": 20}, "item_aggregation": "mean"},
                ],
            },
        },
    }
    grid.update(changes)
    path = tmp_path / "GRID.json"
    path.write_text(json.dumps(grid))
    return path


def test_every_configuration_must_have_the_same_number_of_points(tmp_path: Path) -> None:
    grid = json.loads(_grid(tmp_path).read_text())
    grid["configurations"]["pfedrec"]["points"].pop()
    (tmp_path / "bad.json").write_text(json.dumps(grid))
    with pytest.raises(ValueError, match="same number of points"):
        load_grid(tmp_path / "bad.json")


def test_point_ids_are_unique_and_methods_known(tmp_path: Path) -> None:
    grid = json.loads(_grid(tmp_path).read_text())
    grid["configurations"]["pfedrec"]["points"][1]["id"] = "k1_lr0.1_eta80"
    (tmp_path / "dup.json").write_text(json.dumps(grid))
    with pytest.raises(ValueError, match="unique"):
        load_grid(tmp_path / "dup.json")
    grid = json.loads(_grid(tmp_path).read_text())
    grid["configurations"]["pfedrec"]["method"] = "fedavg"
    (tmp_path / "unknown.json").write_text(json.dumps(grid))
    with pytest.raises(ValueError, match="unknown method"):
        load_grid(tmp_path / "unknown.json")


def test_a_point_runs_validation_only_single_threaded_without_state_files(tmp_path: Path) -> None:
    grid = load_grid(_grid(tmp_path))
    command = point_command(grid, "personalized", grid.configurations["personalized"].points[1], tmp_path / "out")
    text = " ".join(command)
    assert "--targets valid" in text and "--save-states none" in text and "--threads 1" in text
    assert "--seed 7" in text and "--rounds 2" in text and "--item-aggregation rowwise" in text
    assert "--set local_epochs=2" in text and "--set lr=0.05" in text and "--set embedding_dim=8" in text
    assert "both" not in command
    # the runner is started in another directory: a relative output path must not move with it
    relative = point_command(grid, "personalized", grid.configurations["personalized"].points[1], Path("some/out"))
    assert Path(relative[relative.index("--out") + 1]) == (Path.cwd() / "some/out/personalized/k2_lr0.05_rowwise")


def test_run_collect_and_select(tmp_path: Path) -> None:
    grid = load_grid(_grid(tmp_path))
    out = tmp_path / "out"
    assert run_grid(grid, out, parallel=2) == {"ok": 4, "invalid": 0, "failed": 0, "skipped": 0}
    assert run_grid(grid, out, parallel=2) == {"ok": 0, "invalid": 0, "failed": 0, "skipped": 4}   # resumable

    table = collect(grid, out)
    assert list(table["configuration"]) == ["personalized", "personalized", "pfedrec", "pfedrec"]
    assert set(table["status"]) == {"ok"} and table["valid_ndcg10"].notna().all()
    assert not any("test" in column for column in table.columns)        # no test metric anywhere
    # The source hash covers the shared runner and the method's own module: one value per method.
    assert (table.groupby("method")["source_sha256"].nunique() == 1).all()
    assert table["source_sha256"].nunique() == 2 and table["bundle_contract"].nunique() == 1

    chosen = select(table, grid)
    assert set(chosen) == {"personalized", "pfedrec"}
    for name, point_id in chosen.items():
        rows = table[table["configuration"] == name]
        assert rows.loc[rows["point"] == point_id, "valid_ndcg10"].iloc[0] == rows["valid_ndcg10"].max()


def test_ties_go_to_the_point_listed_first_and_invalid_points_are_never_selected(tmp_path: Path) -> None:
    grid = load_grid(_grid(tmp_path))
    table = pd.DataFrame({
        "configuration": ["personalized", "personalized", "pfedrec", "pfedrec"],
        "point": ["k1_lr0.005_mean", "k2_lr0.05_rowwise", "k1_lr0.1_eta80", "k1_lr0.4_eta20"],
        "status": ["ok", "ok", "invalid_nonfinite", "ok"],
        "valid_ndcg10": [0.25, 0.25, None, 0.10],
    })
    assert select(table, grid) == {"personalized": "k1_lr0.005_mean", "pfedrec": "k1_lr0.4_eta20"}
    table.loc[3, "status"] = "failed"
    with pytest.raises(ValueError, match="pfedrec"):
        select(table, grid)


def test_a_result_with_test_metrics_or_another_seed_is_refused(tmp_path: Path) -> None:
    grid = load_grid(_grid(tmp_path))
    out = tmp_path / "out"
    run_grid(grid, out, parallel=2)
    results = out / "personalized" / "k1_lr0.005_mean" / "results.json"
    payload = json.loads(results.read_text())
    payload["config"]["targets"] = "both"
    results.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="targets"):
        collect(grid, out)


def test_point_ids_must_follow_the_id_format(tmp_path: Path) -> None:
    grid = json.loads(_grid(tmp_path).read_text())
    grid["configurations"]["personalized"]["points"][0]["id"] = "cheap"
    (tmp_path / "ids.json").write_text(json.dumps(grid))
    with pytest.raises(ValueError, match="id_format"):
        load_grid(tmp_path / "ids.json")


def test_an_edge_selection_extends_every_configuration_by_one_step_on_that_side(tmp_path: Path) -> None:
    grid = load_grid(_grid(tmp_path))
    low = {"personalized": "k1_lr0.005_mean", "pfedrec": "k1_lr0.4_eta20"}
    # personalized has learning rates 0.005 and 0.05, pfedrec 0.1 and 0.4
    assert edge_flags(grid, low) == {"personalized": "low", "pfedrec": "high"}
    both = extend_grid(grid, low)
    added = {name: [(p.id, p.extension) for p in c.points if p.extension] for name, c in both.configurations.items()}
    assert added["personalized"] == [("k1_lr0.00125_mean", "low"), ("k2_lr0.2_rowwise", "high")]
    assert added["pfedrec"] == [("k1_lr0.025_eta80", "low"), ("k1_lr1.6_eta20", "high")]
    assert both.configurations["pfedrec"].points[2].set == {"local_epochs": 1, "lr": 0.025, "lr_eta": 80}
    # the registered points stay first and unchanged, so ties still go to them
    for name, configuration in grid.configurations.items():
        kept = both.configurations[name].points[:len(configuration.points)]
        assert [(p.id, p.set, p.item_aggregation, p.extension) for p in kept] == \
            [(p.id, p.set, p.item_aggregation, "") for p in configuration.points]

    one_side = extend_grid(grid, {"personalized": "k1_lr0.005_mean", "pfedrec": "k1_lr0.1_eta80"})
    assert {p.extension for c in one_side.configurations.values() for p in c.points} == {"", "low"}
    assert [p.id for p in one_side.configurations["pfedrec"].points if p.extension] == ["k1_lr0.025_eta80"]

    dump_grid(both, tmp_path / "GRID_EXT.json")
    again = load_grid(tmp_path / "GRID_EXT.json")
    assert [(p.id, p.extension) for p in again.configurations["pfedrec"].points] == \
        [(p.id, p.extension) for p in both.configurations["pfedrec"].points]
    with pytest.raises(ValueError, match="already extended"):
        extend_grid(again, low)


def test_no_extension_when_no_selection_sits_on_an_edge(tmp_path: Path) -> None:
    raw = json.loads(_grid(tmp_path).read_text())
    raw["configurations"]["personalized"]["points"].append(
        {"id": "k1_lr0.5_mean", "set": {"local_epochs": 1, "lr": 0.5}, "item_aggregation": "mean"})
    raw["configurations"]["pfedrec"]["points"].append(
        {"id": "k1_lr1.6_eta80", "set": {"local_epochs": 1, "lr": 1.6, "lr_eta": 80}, "item_aggregation": "mean"})
    (tmp_path / "three.json").write_text(json.dumps(raw))
    grid = load_grid(tmp_path / "three.json")
    chosen = {"personalized": "k2_lr0.05_rowwise", "pfedrec": "k1_lr0.4_eta20"}
    assert edge_flags(grid, chosen) == {"personalized": "interior", "pfedrec": "interior"}
    assert extend_grid(grid, chosen) is None


def test_an_extension_must_keep_the_budgets_equal(tmp_path: Path) -> None:
    raw = json.loads(_grid(tmp_path).read_text())
    raw["configurations"]["pfedrec"]["points"][1] = {
        "id": "k1_lr0.1_eta20", "set": {"local_epochs": 1, "lr": 0.1, "lr_eta": 20}, "item_aggregation": "mean"}
    (tmp_path / "single.json").write_text(json.dumps(raw))
    grid = load_grid(tmp_path / "single.json")       # pfedrec now has one learning rate: two points on its edge
    chosen = {"personalized": "k1_lr0.005_mean", "pfedrec": "k1_lr0.1_eta80"}
    assert edge_flags(grid, chosen) == {"personalized": "low", "pfedrec": "single"}
    with pytest.raises(ValueError, match="same number of points"):
        extend_grid(grid, chosen)


def test_the_table_command_writes_the_table_the_selection_and_the_file_hashes(tmp_path: Path, capsys) -> None:
    grid_path = _grid(tmp_path)
    out = tmp_path / "out"
    assert main(["run", "--grid", str(grid_path), "--out", str(out), "--parallel", "2"]) == 0
    assert main(["table", "--grid", str(grid_path), "--out", str(out)]) == 0

    table = pd.read_csv(out / "TUNING_TABLE.csv")
    assert len(table) == 4 and (table["valid_ndcg10_se"] > 0).all()
    assert not any("test" in c for c in table.columns)
    selection = json.loads((out / "SELECTED.json").read_text())
    reference = selection["itempop"]["overall"]["valid_ndcg10"]
    assert list(table["above_itempop"]) == list(table["valid_ndcg10"] > reference)
    assert set(selection["selected"]) == {"personalized", "pfedrec"}
    assert len(selection["grid_sha256"]) == 64 and 0.0 <= selection["itempop"]["overall"]["valid_ndcg10"] <= 1.0
    assert not any("test" in key for key in selection["itempop"]["overall"])
    for name, entry in selection["selected"].items():
        rows = table[table["configuration"] == name]
        assert entry["valid_ndcg10"] == pytest.approx(rows["valid_ndcg10"].max())
        assert entry["edge"] in ("low", "high", "interior", "single")
        other = rows.loc[rows["point"] == entry["runner_up"], "valid_ndcg10"].iloc[0]
        assert entry["difference_to_runner_up"]["mean"] == pytest.approx(entry["valid_ndcg10"] - other)
        assert entry["difference_to_runner_up"]["n"] == 16 and entry["difference_to_runner_up"]["se"] >= 0.0
    assert set(selection["selection_on_edge"]) == {"low", "high"} and selection["extension_sides"] == []
    hashes = (out / "RUNS_SHA256.txt").read_text().splitlines()
    assert len(hashes) == 8 and all(len(line.split("  ")[0]) == 64 for line in hashes)

    # the extension grid, if triggered, is written by its own command and can be run and tabulated
    code = main(["extend", "--grid", str(grid_path), "--out", str(out)])
    triggered = [side for side in ("low", "high") if selection["selection_on_edge"][side]]
    assert code == 0 and (out / "GRID_EXT.json").exists() == bool(triggered)
    assert triggered, "two learning rates per configuration: the selection is always on an edge"
    assert main(["run", "--grid", str(out / "GRID_EXT.json"), "--out", str(out), "--parallel", "2"]) == 0
    assert main(["table", "--grid", str(out / "GRID_EXT.json"), "--out", str(out)]) == 0
    extended = json.loads((out / "SELECTED.json").read_text())
    assert extended["extension_sides"] == triggered and extended["grid_already_extended"] is True


def test_the_paired_difference_is_the_difference_of_the_means(tmp_path: Path) -> None:
    grid = load_grid(_grid(tmp_path))
    out = tmp_path / "out"
    run_grid(grid, out, parallel=2)
    table = collect(grid, out)
    rows = table[table["configuration"] == "personalized"].set_index("point")["valid_ndcg10"]
    diff = paired_difference(out, "personalized", "k1_lr0.005_mean", "k2_lr0.05_rowwise")
    assert diff["mean"] == pytest.approx(rows["k1_lr0.005_mean"] - rows["k2_lr0.05_rowwise"])
    assert diff["n"] == 16


def test_recheck_reruns_one_point_and_compares_it_byte_for_byte(tmp_path: Path) -> None:
    grid_path = _grid(tmp_path)
    out = tmp_path / "out"
    assert main(["run", "--grid", str(grid_path), "--out", str(out), "--parallel", "2"]) == 0
    arguments = ["recheck", "--grid", str(grid_path), "--out", str(out), "--configuration", "personalized",
                 "--point", "k1_lr0.005_mean"]
    assert main(arguments) == 0
    report = json.loads((out / "RECHECK_personalized__k1_lr0.005_mean.json").read_text())
    assert report["per_user_csv_identical"] is True and report["final_global_sha256_equal"] is True
    assert report["configuration"] == "personalized" and report["point"] == "k1_lr0.005_mean"
    # a changed original is detected
    csv = out / "personalized" / "k1_lr0.005_mean" / "per_user.csv"
    csv.write_text(csv.read_text().replace(",1,", ",2,", 1))
    assert main(arguments) == 1


def _edit_result(out: Path, name: str, point: str, change) -> None:
    path = out / name / point / "results.json"
    payload = json.loads(path.read_text())
    change(payload)
    path.write_text(json.dumps(payload))


def test_points_from_two_machines_or_with_other_settings_are_refused(tmp_path: Path) -> None:
    grid_path = _grid(tmp_path)
    out = tmp_path / "out"
    assert main(["run", "--grid", str(grid_path), "--out", str(out), "--parallel", "2"]) == 0

    def other_machine(payload):
        payload["environment"]["hostname"] = "another-machine"
    _edit_result(out, "pfedrec", "k1_lr0.4_eta20", other_machine)
    with pytest.raises(ValueError, match="one machine"):
        main(["table", "--grid", str(grid_path), "--out", str(out)])
    assert not (out / "SELECTED.json").exists()

    def same_machine_other_rate(payload):
        payload["environment"]["hostname"] = json.loads(
            (out / "pfedrec" / "k1_lr0.1_eta80" / "results.json").read_text())["environment"]["hostname"]
        payload["config"]["hparams"]["lr"] = 0.2
    _edit_result(out, "pfedrec", "k1_lr0.4_eta20", same_machine_other_rate)
    with pytest.raises(ValueError, match="hyper-parameter lr"):
        main(["table", "--grid", str(grid_path), "--out", str(out)])


def test_a_missing_point_blocks_the_selection(tmp_path: Path, capsys) -> None:
    grid_path = _grid(tmp_path)
    out = tmp_path / "out"
    assert main(["run", "--grid", str(grid_path), "--out", str(out), "--only", "personalized"]) == 0
    assert main(["table", "--grid", str(grid_path), "--out", str(out)]) == 1
    assert not (out / "SELECTED.json").exists()
    assert main(["extend", "--grid", str(grid_path), "--out", str(out)]) == 1
    assert "missing" in capsys.readouterr().out


def test_a_run_made_with_another_seed_is_refused(tmp_path: Path) -> None:
    grid = load_grid(_grid(tmp_path))
    out = tmp_path / "out"
    run_grid(grid, out, parallel=2)

    def other_seed(payload):
        payload["config"]["run_seed"] = 8
    _edit_result(out, "personalized", "k1_lr0.005_mean", other_seed)
    with pytest.raises(ValueError, match="run_seed"):
        collect(grid, out)


def test_the_runner_up_is_the_second_best_valid_point(tmp_path: Path) -> None:
    raw = json.loads(_grid(tmp_path).read_text())
    raw["configurations"]["personalized"]["points"].append(
        {"id": "k1_lr0.5_mean", "set": {"local_epochs": 1, "lr": 0.5}, "item_aggregation": "mean"})
    raw["configurations"]["pfedrec"]["points"].append(
        {"id": "k1_lr1.6_eta80", "set": {"local_epochs": 1, "lr": 1.6, "lr_eta": 80}, "item_aggregation": "mean"})
    grid_path = tmp_path / "three.json"
    grid_path.write_text(json.dumps(raw))
    out = tmp_path / "out"
    assert main(["run", "--grid", str(grid_path), "--out", str(out), "--parallel", "3"]) == 0
    assert main(["table", "--grid", str(grid_path), "--out", str(out)]) == 0
    table = pd.read_csv(out / "TUNING_TABLE.csv")
    selection = json.loads((out / "SELECTED.json").read_text())["selected"]
    for name, entry in selection.items():
        ranked = table[table["configuration"] == name].sort_values("valid_ndcg10", ascending=False, kind="stable")
        assert ranked["valid_ndcg10"].nunique() == 3, "the toy points must differ for this test to mean anything"
        assert [entry["point"], entry["runner_up"]] == list(ranked["point"].iloc[:2])


def test_the_table_records_the_client_sampling_and_the_provenance(tmp_path: Path) -> None:
    grid_path = _grid(tmp_path)
    out = tmp_path / "out"
    assert main(["run", "--grid", str(grid_path), "--out", str(out), "--parallel", "2"]) == 0
    assert main(["table", "--grid", str(grid_path), "--out", str(out)]) == 0
    table = pd.read_csv(out / "TUNING_TABLE.csv")
    assert set(table["clients_per_round"]) == {8} and set(table["rounds_recorded"]) == {2}      # 16 users x 0.5
    assert set(table["min_clients"]) == {8} and set(table["max_clients"]) == {8}
    assert table["selection_sha256"].nunique() == 1 and (table["selection_sha256"].str.len() == 64).all()
    first = json.loads((out / "personalized" / "k1_lr0.005_mean" / "results.json").read_text())
    assert set(table["never_sampled"]) == {len(first["never_sampled_users"])}
    provenance = json.loads((out / "SELECTED.json").read_text())["provenance"]
    assert provenance["torch_threads"] == [1] and len(provenance["hostname"]) == 1
    assert len(provenance["git_commit"]) >= 1 and set(provenance["source_sha256"]) == {"personalized", "pfedrec"}
    assert provenance["never_sampled_max"] == len(first["never_sampled_users"])
    assert provenance["clients_per_round"] == [8] and provenance["rounds_recorded"] == [2]
    assert provenance["selection_sha256"] == [table["selection_sha256"].iloc[0]]


def test_a_run_with_another_client_sampling_or_thread_count_is_refused(tmp_path: Path) -> None:
    grid_path = _grid(tmp_path)
    out = tmp_path / "out"
    assert main(["run", "--grid", str(grid_path), "--out", str(out), "--parallel", "2"]) == 0

    def swap_two_clients(payload):          # same counts, another selection
        rounds = payload["selected_clients_per_round"]
        missing = sorted(set(range(16)) - set(rounds[0]))[0]
        rounds[0][0] = missing
    _edit_result(out, "pfedrec", "k1_lr0.4_eta20", swap_two_clients)
    with pytest.raises(ValueError, match="client selection"):
        main(["table", "--grid", str(grid_path), "--out", str(out)])

    def drop_a_client(payload):
        payload["selected_clients_per_round"][1].pop()
    for name, point in (("personalized", "k1_lr0.005_mean"), ("personalized", "k2_lr0.05_rowwise"),
                        ("pfedrec", "k1_lr0.1_eta80"), ("pfedrec", "k1_lr0.4_eta20")):
        _edit_result(out, name, point, drop_a_client)
    with pytest.raises(ValueError, match="clients per round"):
        main(["table", "--grid", str(grid_path), "--out", str(out)])


def test_runs_with_more_than_one_thread_are_refused(tmp_path: Path) -> None:
    grid_path = _grid(tmp_path)
    out = tmp_path / "out"
    assert main(["run", "--grid", str(grid_path), "--out", str(out), "--parallel", "2"]) == 0

    def two_threads(payload):
        payload["environment"]["torch_threads"] = 2
    for name, point in (("personalized", "k1_lr0.005_mean"), ("personalized", "k2_lr0.05_rowwise"),
                        ("pfedrec", "k1_lr0.1_eta80"), ("pfedrec", "k1_lr0.4_eta20")):
        _edit_result(out, name, point, two_threads)
    with pytest.raises(ValueError, match="one torch thread"):
        main(["table", "--grid", str(grid_path), "--out", str(out)])


def test_the_table_holds_every_setting_the_library_versions_and_group_errors(tmp_path: Path) -> None:
    grid_path = _grid(tmp_path)
    out = tmp_path / "out"
    assert main(["run", "--grid", str(grid_path), "--out", str(out), "--parallel", "2"]) == 0
    assert main(["table", "--grid", str(grid_path), "--out", str(out)]) == 0
    table = pd.read_csv(out / "TUNING_TABLE.csv")
    personalized = table[table["configuration"] == "personalized"]
    assert set(personalized["hp_embedding_dim"]) == {8} and set(personalized["hp_batch_size"]) == {256}
    assert set(personalized["hp_dropout"]) == {0.1} and set(personalized["hp_num_negatives"]) == {1}
    assert set(table["eval_every"]) == {1} and set(table["device"]) == {"cpu"}
    for column in ("torch_version", "numpy_version", "python_version"):
        assert table[column].nunique() == 1 and table[column].notna().all()
    assert {"valid_ndcg10_sparse_se", "valid_ndcg10_medium_se", "valid_ndcg10_dense_se", "failed_round"} <= set(table.columns)
    selection = json.loads((out / "SELECTED.json").read_text())
    provenance = selection["provenance"]
    assert len(provenance["tool_sha256"]) == 64 and len(provenance["torch_version"]) == 1
    assert "head_at_table" in provenance
    for name, entry in selection["selected"].items():
        gap = entry["difference_to_itempop"]
        assert gap["mean"] == pytest.approx(entry["valid_ndcg10"] - selection["itempop"]["overall"]["valid_ndcg10"])
        assert gap["n"] == 16 and gap["se"] >= 0.0
        rate = entry["axes"]["lr"]
        assert rate["value"] == entry["settings"]["lr"]
        assert (rate["lowest"], rate["highest"]) == (entry["edge"] == "low", entry["edge"] == "high")
        assert set(entry["axes"]["local_epochs"]) == {"value", "lowest", "highest"}

    def other_torch(payload):
        payload["environment"]["torch_version"] = "0.0.1"
    _edit_result(out, "pfedrec", "k1_lr0.4_eta20", other_torch)
    with pytest.raises(ValueError, match="library"):
        main(["table", "--grid", str(grid_path), "--out", str(out)])


def test_the_ranks_of_every_point_are_written_so_that_the_table_can_be_rebuilt(tmp_path: Path) -> None:
    from fedrec_foundation.v2.ranking import ndcg_at_k

    grid_path = _grid(tmp_path)
    out = tmp_path / "out"
    assert main(["run", "--grid", str(grid_path), "--out", str(out), "--parallel", "2"]) == 0
    assert main(["table", "--grid", str(grid_path), "--out", str(out)]) == 0
    first = (out / "VALID_RANKS.csv.gz").read_bytes()
    assert first[4:8] == b"\x00\x00\x00\x00"            # no timestamp in the gzip header: the same bytes on any day
    ranks = pd.read_csv(out / "VALID_RANKS.csv.gz")
    table = pd.read_csv(out / "TUNING_TABLE.csv")
    selection = json.loads((out / "SELECTED.json").read_text())
    assert list(ranks.columns[:2]) == ["user_idx", "itempop"] and len(ranks) == 16 and ranks.shape[1] == 2 + 4
    for _, row in table.iterrows():
        column = f"{row['configuration']}/{row['point']}"
        rebuilt = sum(ndcg_at_k(int(rank)) for rank in ranks[column]) / len(ranks)
        assert rebuilt == pytest.approx(row["valid_ndcg10"])
    rebuilt = sum(ndcg_at_k(int(rank)) for rank in ranks["itempop"]) / len(ranks)
    assert rebuilt == pytest.approx(selection["itempop"]["overall"]["valid_ndcg10"])
    assert main(["table", "--grid", str(grid_path), "--out", str(out)]) == 0
    assert (out / "VALID_RANKS.csv.gz").read_bytes() == first          # the same bytes every time


def test_recheck_compares_the_server_state_and_keeps_every_log(tmp_path: Path) -> None:
    grid_path = _grid(tmp_path)
    out = tmp_path / "out"
    assert main(["run", "--grid", str(grid_path), "--out", str(out), "--parallel", "2"]) == 0
    arguments = ["recheck", "--grid", str(grid_path), "--out", str(out), "--configuration", "pfedrec",
                 "--point", "k1_lr0.1_eta80"]
    assert main(arguments) == 0 and main(arguments) == 0
    report = json.loads((out / "RECHECK_pfedrec__k1_lr0.1_eta80.json").read_text())
    assert report["final_server_state_sha256_equal"] is True and len(report["environment"]) == 2
    assert report["environment"][0]["hostname"] == report["environment"][1]["hostname"]
    log = (out / "recheck" / "pfedrec" / "k1_lr0.1_eta80.log").read_text()
    assert log.count("[tuning] started ") == 2                          # the first log was not overwritten

    def other_server_state(payload):
        payload["final_server_state_sha256"] = "0" * 64
    _edit_result(out, "pfedrec", "k1_lr0.1_eta80", other_server_state)
    assert main(arguments) == 1


def test_a_cut_off_results_file_is_set_aside_and_the_point_runs_again(tmp_path: Path) -> None:
    grid = load_grid(_grid(tmp_path))
    out = tmp_path / "out"
    assert run_grid(grid, out, parallel=2)["ok"] == 4
    target = out / "personalized" / "k1_lr0.005_mean"
    whole = (target / "results.json").read_text()
    (target / "results.json").write_text(whole[: len(whole) // 2])
    counts = run_grid(grid, out, parallel=2)
    assert counts == {"ok": 1, "invalid": 0, "failed": 0, "skipped": 3}
    assert (target / "results.json.partial").exists()
    assert json.loads((target / "results.json").read_text())["status"] == "ok"


def test_a_round_with_too_many_clients_is_refused(tmp_path: Path) -> None:
    grid_path = _grid(tmp_path)
    out = tmp_path / "out"
    assert main(["run", "--grid", str(grid_path), "--out", str(out), "--parallel", "2"]) == 0

    def one_more_client(payload):
        rounds = payload["selected_clients_per_round"]
        rounds[0].append(sorted(set(range(16)) - set(rounds[0]))[0])
    for name, point in (("personalized", "k1_lr0.005_mean"), ("personalized", "k2_lr0.05_rowwise"),
                        ("pfedrec", "k1_lr0.1_eta80"), ("pfedrec", "k1_lr0.4_eta20")):
        _edit_result(out, name, point, one_more_client)
    with pytest.raises(ValueError, match="clients per round"):
        main(["table", "--grid", str(grid_path), "--out", str(out)])


def _as_diverged(out: Path, name: str, point: str, failed_round: int, keep_selection: bool = True) -> None:
    """Rewrite a finished run as the runner leaves a diverged one: stopped early, nothing scored."""
    def change(payload):
        payload["status"], payload["failed_round"] = "invalid_nonfinite", failed_round
        payload["failure"] = "the aggregated global state holds non-finite values"
        payload["selected_clients_per_round"] = payload["selected_clients_per_round"][:failed_round]
        if not keep_selection:
            rounds = payload["selected_clients_per_round"]
            rounds[0][0] = sorted(set(range(16)) - set(rounds[0]))[0]
        payload["train_loss_per_round"] = payload["train_loss_per_round"][:failed_round - 1]
        payload["in_loop"], payload["summary"] = [], None
    _edit_result(out, name, point, change)
    for leftover in ("per_user.csv", "per_user.csv.meta.json"):
        (out / name / point / leftover).unlink()


def test_a_run_that_diverged_early_is_tabulated_as_invalid_and_never_selected(tmp_path: Path) -> None:
    grid_path = _grid(tmp_path)
    out = tmp_path / "out"
    assert main(["run", "--grid", str(grid_path), "--out", str(out), "--parallel", "2"]) == 0
    _as_diverged(out, "personalized", "k2_lr0.05_rowwise", failed_round=1)
    assert main(["table", "--grid", str(grid_path), "--out", str(out)]) == 0
    table = pd.read_csv(out / "TUNING_TABLE.csv").set_index(["configuration", "point"])
    row = table.loc[("personalized", "k2_lr0.05_rowwise")]
    assert row["status"] == "invalid_nonfinite" and row["failed_round"] == 1 and row["rounds_recorded"] == 1
    assert pd.isna(row["valid_ndcg10"]) and pd.isna(row["final_train_loss"])
    selection = json.loads((out / "SELECTED.json").read_text())
    chosen = selection["selected"]["personalized"]
    assert chosen["point"] == "k1_lr0.005_mean" and chosen["invalid_points"] == 1 and chosen["runner_up"] is None
    assert selection["provenance"]["rounds_recorded"] == [1, 2] and len(selection["provenance"]["selection_sha256"]) == 1
    ranks = pd.read_csv(out / "VALID_RANKS.csv.gz")
    assert "personalized/k2_lr0.05_rowwise" not in ranks.columns and ranks.shape[1] == 2 + 3
    assert main(["extend", "--grid", str(grid_path), "--out", str(out)]) == 0


def test_a_diverged_run_must_still_follow_the_common_client_selection(tmp_path: Path) -> None:
    grid_path = _grid(tmp_path)
    out = tmp_path / "out"
    assert main(["run", "--grid", str(grid_path), "--out", str(out), "--parallel", "2"]) == 0
    _as_diverged(out, "personalized", "k2_lr0.05_rowwise", failed_round=1, keep_selection=False)
    with pytest.raises(ValueError, match="client selection"):
        main(["table", "--grid", str(grid_path), "--out", str(out)])


def test_a_run_that_stopped_early_without_a_failure_is_refused(tmp_path: Path) -> None:
    grid_path = _grid(tmp_path)
    out = tmp_path / "out"
    assert main(["run", "--grid", str(grid_path), "--out", str(out), "--parallel", "2"]) == 0

    def one_round_only(payload):
        payload["selected_clients_per_round"] = payload["selected_clients_per_round"][:1]
    _edit_result(out, "pfedrec", "k1_lr0.4_eta20", one_round_only)
    with pytest.raises(ValueError, match="number of rounds"):
        main(["table", "--grid", str(grid_path), "--out", str(out)])


def test_a_really_diverging_configuration_goes_through_the_whole_tool(tmp_path: Path) -> None:
    """An absurd learning rate overflows float32 in the second local epoch: the runner must end the run as
    invalid, and the tool must tabulate it, select around it and still apply the edge rule."""
    raw = json.loads(_grid(tmp_path).read_text())
    raw["configurations"]["personalized"]["points"].append(
        {"id": "k2_lr1e+30_rowwise", "set": {"local_epochs": 2, "lr": 1e30}, "item_aggregation": "rowwise"})
    raw["configurations"]["pfedrec"]["points"].append(
        {"id": "k1_lr1.6_eta80", "set": {"local_epochs": 1, "lr": 1.6, "lr_eta": 80}, "item_aggregation": "mean"})
    grid_path = tmp_path / "diverging.json"
    grid_path.write_text(json.dumps(raw))
    out = tmp_path / "out"
    assert main(["run", "--grid", str(grid_path), "--out", str(out), "--parallel", "3"]) == 0   # invalid is not failed
    result = json.loads((out / "personalized" / "k2_lr1e+30_rowwise" / "results.json").read_text())
    assert result["status"] == "invalid_nonfinite" and result["failed_round"] == 1 and result["summary"] is None
    assert main(["table", "--grid", str(grid_path), "--out", str(out)]) == 0
    selection = json.loads((out / "SELECTED.json").read_text())["selected"]["personalized"]
    assert selection["point"] != "k2_lr1e+30_rowwise" and selection["invalid_points"] == 1
    assert main(["run", "--grid", str(grid_path), "--out", str(out), "--parallel", "3"]) == 0   # and it is not re-run


def test_a_diverged_run_must_hold_exactly_the_rounds_up_to_its_failure(tmp_path: Path) -> None:
    grid_path = _grid(tmp_path)
    out = tmp_path / "out"
    assert main(["run", "--grid", str(grid_path), "--out", str(out), "--parallel", "2"]) == 0

    def failure_without_stop(payload):          # says it failed in round 1 but holds both rounds
        payload["status"], payload["failed_round"], payload["summary"] = "invalid_nonfinite", 1, None
    _edit_result(out, "personalized", "k2_lr0.05_rowwise", failure_without_stop)
    with pytest.raises(ValueError, match="number of rounds"):
        main(["table", "--grid", str(grid_path), "--out", str(out)])


def test_the_probe_runs_the_whole_flow_for_the_four_methods_on_a_tiny_bundle(tmp_path: Path, capsys) -> None:
    """The wrapper starts with it: a machine that cannot tabulate must fail in a minute, not after the grid."""
    out = tmp_path / "probe"
    assert main(["probe", "--out", str(out)]) == 0
    selection = json.loads((out / "runs" / "SELECTED.json").read_text())
    assert set(selection["selected"]) == {"baseline", "personalized", "pfedrec", "adaptive_sum"}
    assert (out / "runs" / "VALID_RANKS.csv.gz").exists() and (out / "runs" / "GRID_EXT.json").exists()
    rechecks = sorted(path.name for path in (out / "runs").glob("RECHECK_*.json"))
    assert len(rechecks) == 4 and all(json.loads((out / "runs" / name).read_text())["per_user_csv_identical"] for name in rechecks)
    assert "probe passed" in capsys.readouterr().out
    with pytest.raises(SystemExit):                      # every other command still needs its grid
        main(["table", "--out", str(out)])
