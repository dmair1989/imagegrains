import hashlib
import importlib
import os
from pathlib import Path
import pkgutil
import subprocess
import sys
from unittest.mock import Mock
import warnings

import imagegrains
import numpy as np
import pytest
from cellpose import core, io
from matplotlib.figure import Figure
from imagegrains import data_loader, grainsizing, gsd_uncertainty, plotting, segmentation_helper


def test_package_source_compiles():
    """
    Test that all Python source files in the package compile without syntax errors.
    """
    package_dir = Path(__file__).resolve().parents[1] / "src" / "imagegrains"
    for source_file in package_dir.rglob("*.py"):
        compile(source_file.read_bytes(), str(source_file), "exec")


def test_package_modules_import():
    """
    Test that all modules in the package can be imported without errors.
    """
    for module in pkgutil.walk_packages(imagegrains.__path__,
                                        imagegrains.__name__ + "."):
        importlib.import_module(module.name)


def test_cli_help_runs():
    """
    Test that the CLI help command runs successfully and displays the expected options.
    """
    result = subprocess.run(
        [sys.executable, "-m", "imagegrains", "--help"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()
    assert "--img_dir" in result.stdout


@pytest.mark.skipif(
    os.environ.get("GITHUB_ACTIONS") == "true",
    reason="GPU availability depends on the local machine",
)
def test_gpu_available():
    """Check that Cellpose can use a GPU on this platform."""
    if core.use_gpu():
        return

    message = "No GPU is available to Cellpose."
    message_2 = "Check your pytorch installation. For more details, see https://github.com/dmair1989/imagegrains#gpu-support"
    if sys.platform == "darwin":
        pytest.fail(message)
    elif sys.platform == "win32" or sys.platform.startswith("linux"):
        warnings.warn(f"{message} {message_2}", RuntimeWarning, stacklevel=1)
    else:
        pytest.skip(f"{message} {message_2}")


@pytest.mark.skipif(
    os.environ.get("GITHUB_ACTIONS") == "true",
    reason="Default model weights are not installed on GitHub Actions",
)
def test_default_model_weights_available():
    """Check that the default model weights are available locally."""
    model_name = ("IG2_full_set_cp_SAM"
                  if imagegrains.__cp_version__ > 3 else "IG2_full_set.200525")
    model_path = Path.home() / "imagegrains" / "models" / model_name
    assert model_path.is_file(), (
        f"Default model weights not found at {model_path}. "
        "Run: python -m imagegrains --download_data True")
    assert model_path.stat(
    ).st_size > 0, f"Default model weights are empty: {model_path}"


@pytest.mark.parametrize("cp_version", [3, 4])
def test_download_files_reuses_existing_files(tmp_path, monkeypatch,
                                              cp_version):

    def retrieve(url, destination):
        Path(destination).write_bytes(b"demo data")

    def download_model(url, destination):
        Path(destination).write_bytes(b"model")

    retrieve_mock = Mock(side_effect=retrieve)
    model_mock = Mock(side_effect=download_model)
    request_mock = Mock(return_value=Mock(content=b"model"))
    monkeypatch.setattr(data_loader.urllib.request, "urlretrieve",
                        retrieve_mock)
    monkeypatch.setattr(data_loader, "download_url_to_file", model_mock)
    monkeypatch.setattr(data_loader.requests, "get", request_mock)

    assert data_loader.download_files(tmp_path,
                                      cp_version) == tmp_path.as_posix()
    assert retrieve_mock.call_count == 26
    assert model_mock.call_count == (1 if cp_version > 3 else 0)
    assert request_mock.call_count == (4 if cp_version <= 3 else 0)

    cached = tmp_path / "notebooks" / "1_image_segmentation.ipynb"
    cached.write_bytes(b"local edits")
    retrieve_mock.reset_mock()
    model_mock.reset_mock()
    request_mock.reset_mock()
    data_loader.download_files(tmp_path, cp_version)
    retrieve_mock.assert_not_called()
    model_mock.assert_not_called()
    request_mock.assert_not_called()
    assert cached.read_bytes() == b"local edits"

    missing = [
        tmp_path / "notebooks" / "2_grain_sizes.ipynb",
        tmp_path / "demo_data" / "FH" / "test" / "4_P1060348_3.jpg",
        tmp_path / "demo_data" / "FH" / "train" / "1_P1060330_1.jpg",
        tmp_path / "demo_data" / "K1" / "K1_C2_385.jpg",
    ]
    model = tmp_path / "models" / ("IG2_full_set_cp_SAM" if cp_version > 3 else
                                   "IG2_full_set.200525")
    for path in [*missing, model]:
        path.unlink()
    data_loader.download_files(tmp_path, cp_version)
    assert retrieve_mock.call_count == len(missing)
    assert all(
        any(call.args[0].endswith(path.relative_to(tmp_path).as_posix())
            for call in retrieve_mock.call_args_list) for path in missing)
    if cp_version > 3:
        assert model_mock.call_count == 1
        assert Path(model_mock.call_args.args[1]) == model
        request_mock.assert_not_called()
    else:
        assert request_mock.call_count == 1
        assert request_mock.call_args.args[0].endswith("/" + model.name)
        model_mock.assert_not_called()
    assert model.read_bytes() == b"model"


def test_download_files_retries_incomplete_demo_download(
        tmp_path, monkeypatch):
    failed_name = "1_image_segmentation.ipynb"
    fail = True

    def retrieve(url, destination):
        Path(destination).write_bytes(b"partial")
        if fail and url.endswith(failed_name):
            raise OSError("connection interrupted")
        Path(destination).write_bytes(b"complete")

    def download_model(url, destination):
        Path(destination).write_bytes(b"model")

    monkeypatch.setattr(data_loader.urllib.request, "urlretrieve", retrieve)
    monkeypatch.setattr(data_loader, "download_url_to_file", download_model)
    with pytest.warns(RuntimeWarning, match="connection interrupted"):
        data_loader.download_files(tmp_path, cp_version=4)
    target = tmp_path / "notebooks" / failed_name
    assert not target.exists()
    assert len(list(target.parent.iterdir())) == 4

    fail = False
    data_loader.download_files(tmp_path, cp_version=4)
    assert target.read_bytes() == b"complete"


def test_download_ct_stack_uses_zenodo_24848088(tmp_path, monkeypatch):
    content = b"demo CT stack"
    checksum = hashlib.md5(content).hexdigest()

    def download(url, destination, progress=True):
        assert url == (
            "https://zenodo.org/records/24848088/files/"
            "CTD_003_200_600.tif?download=1")
        Path(destination).write_bytes(content)

    download_mock = Mock(side_effect=download)
    monkeypatch.setattr(data_loader, "download_url_to_file", download_mock)

    stack_path = Path(data_loader.download_ct_stack(tmp_path, md5=checksum))
    assert stack_path == (
        tmp_path / "demo_data" / "CTD003" / "CTD_003_200_600.tif")
    assert stack_path.read_bytes() == content

    data_loader.download_ct_stack(tmp_path, md5=checksum)
    download_mock.assert_called_once()

    stack_path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        data_loader.download_ct_stack(tmp_path, md5=checksum)


def test_full_workflow_in_memory(monkeypatch):
    """Run the notebook's analysis using the bundled mask as a prediction."""
    data_dir = Path(
        __file__).resolve().parents[1] / "demo_data" / "FH" / "test"
    image_path = data_dir / "4_P1060348_3.jpg"
    image = io.imread(str(image_path))
    reference_mask = io.imread(str(data_dir / "4_P1060348_3_mask.tif"))
    assert reference_mask.shape == image.shape[:2]

    model = Mock()
    model.eval.return_value = ([reference_mask], [], [])
    masks, _, _ = segmentation_helper.predict_single_image(image_path,
                                                           model,
                                                           return_results=True,
                                                           save_masks=False,
                                                           mute=True)
    model.eval.assert_called_once()
    np.testing.assert_array_equal(model.eval.call_args.args[0][0], image)
    np.testing.assert_array_equal(masks[0], reference_mask)

    filters = {"edge": [True, 0.1], "px_cutoff": [True, 8]}
    resampled, xx, yy = grainsizing.resample_masks(masks[0],
                                                   filters=filters,
                                                   grid_size=18,
                                                   mute=True)
    assert resampled.shape == reference_mask.shape
    assert xx.shape == yy.shape and xx.size > 0
    assert np.any(resampled)
    assert set(np.unique(resampled)).issubset(set(np.unique(reference_mask)))

    grains, props = grainsizing.grains_from_masks(resampled, mute=True)
    assert len(grains) == len(props) > 0
    sizes_px = grains["ell: b-axis (px)"].to_numpy(copy=True)
    scaled = grainsizing.scale_grains(grains,
                                      resolution=0.39,
                                      file_id=image_path.stem,
                                      return_results=True,
                                      save_gsds=False)
    sizes_mm = scaled["ell: b-axis (mm)"].to_numpy()
    np.testing.assert_allclose(sizes_mm, sizes_px * 0.39)
    assert np.all(np.isfinite(sizes_mm)) and np.all(sizes_mm > 0)

    result = gsd_uncertainty.dataset_uncertainty(
        gsds=[sizes_mm.tolist()],
        gsd_id=[image_path.stem],
        num_it=20,
        method="bootstrapping",
        mute=True,
        save_results=False,
        return_results=True)[image_path.stem]
    median, upper, lower, gsd = map(np.asarray, result)
    assert all(values.shape == (100, )
               for values in (median, upper, lower, gsd))
    assert all(
        np.all(np.isfinite(values)) for values in (median, upper, lower, gsd))
    assert np.all(lower <= median) and np.all(median <= upper)
    assert np.all(np.diff(gsd) >= 0)

    def read_scaled_grains(*args, **kwargs):
        """Return the precomputed scaled grain sizes."""
        return sizes_mm

    monkeypatch.setattr(data_loader, "read_grains", read_scaled_grains)
    summary = grainsizing.summary_statistics(
        [str(image_path)], [image_path.stem],
        res_dict={image_path.stem: result},
        save_summary=False)
    assert summary.loc[0, "number of grains"] == len(sizes_mm)
    assert summary.loc[0, "D50"] == grainsizing.get_key_percs(gsd,
                                                              perc=[50])[0]

    ax = Figure().subplots()
    plotting.plot_gsd(gsd, ax=ax, label_axes=True, units="mm")
    plotting.plot_gsd_uncert(result, ax=ax)
    assert len(ax.lines) == 1 and len(ax.collections) == 1
