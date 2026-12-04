import os, pickle, hashlib, tempfile, warnings
import pandas as pd
import urllib.request
import requests

from pathlib import Path
from glob import glob
from natsort import natsorted
from tqdm import tqdm
from imagegrains import __cp_version__
from cellpose.utils import download_url_to_file


def _download_demo_file(url, destination):
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as f:
        temporary_path = Path(f.name)
    try:
        urllib.request.urlretrieve(url, temporary_path)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def download_ct_stack(tar_path=None, md5='eac206185638f5b00d130706c4456b9f'):
    """
    Download the CT demo tif stack from Zenodo.

    Parameters
    ----------
    tar_path : str or Path, optional
        Destination directory. Defaults to ``~/imagegrains``.
    md5 : str, optional
        Expected MD5 checksum of the file.

    Returns
    -------
    str
        Path to the stack in POSIX form.
    """
    homepath = Path(tar_path) if tar_path else Path.home().joinpath('imagegrains')
    stack_path = homepath / 'demo_data' / 'CTD175' / 'CTD_175_original_stack.tif'
    stack_path.parent.mkdir(parents=True, exist_ok=True)
    url = 'https://zenodo.org/records/24835089/files/CTD_175_original_stack.tif?download=1'
    if not stack_path.exists():
        download_url_to_file(url, stack_path.as_posix(), progress=True)
    with open(stack_path, 'rb') as f:
        digest = hashlib.md5()
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != md5:
        raise ValueError(f'Checksum mismatch: {stack_path}. Remove the file and retry.')
    return stack_path.as_posix()


def download_files(tar_path=None, cp_version=__cp_version__):
    """
    Download example notebooks, data, and model weights.
    
    Parameters
    ----------
    tar_path : str or Path, optional
        Destination directory. Defaults to ``~/imagegrains``.
    cp_version : int, optional
        Cellpose major version, used to select model weights.
    
    Returns
    -------
    str
        Destination path in POSIX form.
    
    Notes
    -----
    Notebook and demo-data download failures are reported as warnings.
    Existing notebooks, demo data, and model weights are reused.
    """

    if not tar_path:
        homepath = Path.home().joinpath('imagegrains')
    else:
        homepath = Path(tar_path)

    nb_list = [
        '1_image_segmentation.ipynb', '2_grain_sizes.ipynb',
        '3_gsd_analysis.ipynb', '4_train_cellpose_model.ipynb',
        'complete_imagegrains_analysis.ipynb'
    ]
    fh_test_list = ['4_P1060348_3.jpg', '4_P1060348_3_mask.tif']
    fh_train_list = [
        '1_P1060330_1.jpg', '1_P1060330_1_mask.tif', '2_P1060338_0.jpg',
        '2_P1060338_0_mask.tif', '3_P1060343_3.jpg', '3_P1060343_3_mask.tif',
        '5_P1060351_2.jpg', '5_P1060351_2_mask.tif', '6_P1060355_0.jpg',
        '6_P1060355_0_mask.tif', '7_P1060359_3.jpg', '7_P1060359_3_mask.tif'
    ]
    dem_dat_list = [
        'FH_resolutions.csv', 'OM_err.csv', 'SI_err.csv', 'K1/K1_C2_385.jpg',
        'K1/K1_C3_0449.jpg', 'K1_field_measurement.csv', 'res_tSNE.pkl'
    ]
    #model_list = ['fh_boosted_1.170223', 'full_set_1.170223']

    os.makedirs(Path(homepath).as_posix(), exist_ok=True)
    url = "https://raw.githubusercontent.com/dmair1989/imagegrains/main/"
    print(f'>> Checking demo data in {Path(homepath).as_posix()} ...')
    os.makedirs(homepath.joinpath('notebooks'), exist_ok=True)
    for nb in nb_list:
        if homepath.joinpath('notebooks', nb).is_file():
            continue
        try:
            _download_demo_file(f'{url}/notebooks/{nb}',
                                homepath.joinpath('notebooks', nb))
        except Exception as exc:
            warnings.warn(f'Could not download {nb}: {exc}', RuntimeWarning)
    os.makedirs(homepath.joinpath('demo_data', 'FH', 'test'), exist_ok=True)
    for file in fh_test_list:
        if homepath.joinpath('demo_data', 'FH', 'test', file).is_file():
            continue
        try:
            _download_demo_file(
                f'{url}/demo_data/FH/test/{file}',
                homepath.joinpath('demo_data', 'FH', 'test', file))
        except Exception as exc:
            warnings.warn(f'Could not download {file}: {exc}', RuntimeWarning)
    os.makedirs(homepath.joinpath('demo_data', 'FH', 'train'), exist_ok=True)
    for file in fh_train_list:
        if homepath.joinpath('demo_data', 'FH', 'train', file).is_file():
            continue
        try:
            _download_demo_file(
                f'{url}/demo_data/FH/train/{file}',
                homepath.joinpath('demo_data', 'FH', 'train', file))
        except Exception as exc:
            warnings.warn(f'Could not download {file}: {exc}', RuntimeWarning)
    os.makedirs(homepath.joinpath('demo_data', 'K1'), exist_ok=True)
    for file in dem_dat_list:
        if homepath.joinpath('demo_data', file).is_file():
            continue
        try:
            _download_demo_file(f'{url}/demo_data/{file}',
                                homepath.joinpath('demo_data', file))
        except Exception as exc:
            warnings.warn(f'Could not download {file}: {exc}', RuntimeWarning)
    os.makedirs(homepath.joinpath('models'), exist_ok=True)
    ## depreceated: load models from github; keep '/models' on github for older versions
    #for model in model_list:
    #    try:
    #        urllib.request.urlretrieve(f'{url}/models/{model}', homepath.joinpath('models',model))
    #    except:
    #        continue

    ## zenodo archive for IG2 models
    url = 'https://zenodo.org/records/15728186/files/'
    if cp_version > 3:  # only download working models
        model_list2 = ['IG2_full_set_cp_SAM']
        for moid in model_list2:
            source_path = f'{url}{moid}'
            downloadpath = homepath.joinpath('models', moid)
            if os.path.isfile(Path(downloadpath).as_posix()) == True:
                print(
                    f'>> Using cached model weights from: {Path(downloadpath).as_posix()}'
                )
            else:
                print(
                    f'>> Downloading model weights to: {Path(homepath).as_posix()}/models'
                )
                download_url_to_file(source_path, downloadpath)
    else:
        model_list2 = [
            'IG2_full_set.200525', 'IG2_coarse_grains.220425',
            'IG2_baseline.260424', 'IG1_old_set.170223'
        ]
        for moid in tqdm(
                model_list2,
                desc=
                f'>> Downloading model weights to: {Path(homepath).as_posix()}/models',
                unit='file(s)'):
            source_path = f'{url}{moid}'
            downloadpath = homepath.joinpath('models', moid)
            if downloadpath.is_file():
                continue
            content_in_bytes = requests.get(str(source_path)).content
            assert type(content_in_bytes) is bytes
            temporary_path = None
            try:
                with tempfile.NamedTemporaryFile(dir=downloadpath.parent, delete=False) as f_out:
                    temporary_path = Path(f_out.name)
                    f_out.write(content_in_bytes)
                temporary_path.replace(downloadpath)
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)
    return Path(homepath).as_posix()


def find_data(image_path,
              mask_str='mask',
              im_str='',
              im_format='jpg',
              mask_format='tif'):
    """
    This function loads images and masks from a directory. The directory can contain a 'train' and 'test' subfolder.

    Parameters
    ----------
    image_path : str or Path
        Dataset directory.
    mask_str, im_str : str, optional
        Filename filters for masks and images.
    im_format, mask_format : str, optional
        Extensions without dots; default to ``'jpg'`` and ``'tif'``.

    Returns
    -------
    tuple of lists
        Training images, training masks, test images, and test masks.
        Without subdirectories, files in ``image_path`` are treated as
        training data and the test lists are empty.

    Notes
    -----
    When subdirectories exist, the function expects both train and test
    subdirectories; otherwise it may fail with an unbound local variable.
    """
    try:
        dirs = next(os.walk(Path(image_path)))[1]
    except StopIteration:
        dirs = []

    working_directory = []

    if not dirs:
        working_directory = Path(image_path)
        train_images = find_imgs_masks(working_directory,
                                       format=im_format,
                                       filter_str=im_str)
        train_masks = find_imgs_masks(working_directory,
                                      format=mask_format,
                                      filter_str=mask_str)
        test_images, test_masks = [], []
    else:
        for dir in dirs:
            if 'test' in dir:
                working_directory = f'{Path(image_path)}/test/'
                test_images = find_imgs_masks(working_directory,
                                              format=im_format,
                                              filter_str=im_str)
                test_masks = find_imgs_masks(working_directory,
                                             format=mask_format,
                                             filter_str=mask_str)
            if 'train' in dir:
                working_directory = f'{Path(image_path)}/train/'
                train_images = find_imgs_masks(working_directory,
                                               format=im_format,
                                               filter_str=im_str)
                train_masks = find_imgs_masks(working_directory,
                                              format=mask_format,
                                              filter_str=mask_str)

    return train_images, train_masks, test_images, test_masks


def find_imgs_masks(image_path, format='', filter_str=''):
    """
    Find files matching an extension and filename filter.
    
    Parameters
    ----------
    image_path : str or Path
        Directory to search.
    format : str, optional
        Extension without a dot.
    filter_str : str, optional
        Text included in the filename pattern.
    
    Returns
    -------
    list of str
        Naturally sorted matching paths.
    """

    ret_list = natsorted(glob(f'{Path(image_path)}/*{filter_str}*.{format}'))
    return ret_list


def dataset_loader(image_directories,
                   image_format='jpg',
                   label_format='tif',
                   pred_format='tif',
                   label_str='',
                   pred_str=''):
    """
    Loads images, labels, and predictions from a folder or list of folders.

    Parameters
    ----------
    image_directories : str or Path
        Dataset directory to search.
    image_format, label_format, pred_format : str, optional
        Extensions without dots; default to ``'jpg'``, ``'tif'``, and
        ``'tif'``, respectively.
    label_str, pred_str : str, optional
        Filename filters for labels and predictions.

    Returns
    -------
    tuple of lists
        Image, label, and prediction paths.    
    """

    imgs, lbls, preds = [], [], []

    if type(image_directories) == list:
        dirs = []
        for x in range(len(image_directories)):
            try:
                dirs += next(os.walk(Path(image_directories[x])))[1]
            except StopIteration:
                continue
    else:
        try:
            dirs = next(os.walk(Path(image_directories)))[1]
        except StopIteration:
            dirs = []

    image_directory = []

    if dirs:
        for dir in dirs:
            if 'test' in dir:
                image_directory += [f'{Path(image_directories)}/test/']
            if 'train' in dir:
                image_directory += [f'{Path(image_directories)}/train/']
            if 'predictions' in dir:
                image_directory += [f'{Path(image_directories)}/predictions/']
        for dir in image_directory:
            imgs1, lbls1, preds1 = load_from_folders(dir,
                                                     image_format=image_format,
                                                     label_format=label_format,
                                                     pred_format=pred_format,
                                                     label_str=label_str,
                                                     pred_str=pred_str)
            imgs += imgs1
            lbls += lbls1
            preds += preds1
            if not imgs:
                image_directory = image_directories
                imgs1, lbls1, preds1 = load_from_folders(
                    image_directory,
                    image_format=image_format,
                    label_format=label_format,
                    pred_format=pred_format,
                    label_str=label_str,
                    pred_str=pred_str)
                imgs += imgs1
                lbls += lbls1

    if not image_directory:
        image_directory = image_directories
        imgs1, lbls1, preds1 = load_from_folders(image_directory,
                                                 image_format=image_format,
                                                 label_format=label_format,
                                                 pred_format=pred_format,
                                                 label_str=label_str,
                                                 pred_str=pred_str)
        imgs += imgs1
        lbls += lbls1
        preds += preds1

    return imgs, lbls, preds


def load_from_folders(image_directory,
                      label_directory='',
                      pred_directory='',
                      image_format='jpg',
                      label_format='tif',
                      pred_format='tif',
                      label_str='',
                      pred_str=''):
    """
    Loads images, labels, and predictions from separate folders.

    Parameters
    ----------
    image_directory : str or Path
        Directory containing images.
    label_directory, pred_directory : str or Path, optional
        Separate label and prediction directories. Empty values use the
        image directory.
    image_format, label_format, pred_format : str, optional
        Extensions without dots; default to ``'jpg'``, ``'tif'``, and
        ``'tif'``, respectively.
    label_str, pred_str : str, optional
        Filename filters for labels and predictions.

    Returns
    -------
    tuple of lists
        Naturally sorted image, label, and prediction paths.

    Notes
    -----
    If no prediction directory is supplied and no predictions match in
    the image directory, its ``predictions`` subdirectory is searched.
    The returned lists are not matched or paired.
    """

    if label_directory:
        lbls = natsorted(
            glob(f'{label_directory}/*{label_str}*.{label_format}'))
    else:
        lbls = natsorted(
            glob(f'{image_directory}/*{label_str}*.{label_format}'))

    if pred_directory:
        preds = natsorted(glob(f'{pred_directory}/*{pred_str}*.{pred_format}'))
    else:
        preds = natsorted(
            glob(f'{image_directory}/*{pred_str}*.{pred_format}'))
        if not preds:
            preds = natsorted(
                glob(
                    f'{image_directory}/predictions/*{pred_str}*.{pred_format}'
                ))

    imgs = natsorted(glob(f'{image_directory}/*.{image_format}'))

    if not any(imgs) and not any(preds) and not any(lbls):
        print('Could not load any images and/or masks.')
    return imgs, lbls, preds


def assert_work_dirs(data_dir, do_subfolders=False):
    """
    Choose working directories beneath a dataset directory.
    
    Parameters
    ----------
    data_dir : str or Path
        Dataset directory.
    do_subfolders : bool, optional
        Include subdirectories beyond ``train`` and ``test``; defaults
        to False.
    
    Returns
    -------
    list of Path
        Selected working directories. The dataset directory is used as
        a fallback and may appear alongside selected subdirectories.
    """
    working_directories = []

    try:
        dirs = next(os.walk(Path(data_dir)))[1]
    except StopIteration:
        dirs = [Path(f'{data_dir}/')]

    if not dirs:
        dirs = [Path(f'{data_dir}/')]

    for dir in dirs:
        if dir == 'train':
            working_directories.append(Path(data_dir).joinpath(dir))
        elif dir == 'test':
            working_directories.append(Path(data_dir).joinpath(dir))
        elif do_subfolders == True:
            working_directories.append(Path(data_dir).joinpath(dir))
        if not working_directories:
            working_directories = [Path(data_dir)]

    return working_directories


def load_eval_res(name, file_path=''):
    """
    Load an evaluation result from a pickle file.

    Parameters
    ----------
    name : str
        Filename stem, without ``.pkl``.
    file_path : str or Path, optional
        Directory containing the file; defaults to the current directory.

    Returns
    -------
    object
    Deserialized pickle contents.
    """

    with open(f'{Path(file_path)}/{name}.pkl', 'rb') as f:
        eval_results = pickle.load(f)

    return eval_results


def load_grain_set(file_dir,
                   gsd_format='csv',
                   gsd_str='grains',
                   return_dataframe=False):
    """
    Loads a list of grain size distributions from a directory.

    Parameters
    ----------
    file_dir : str or Path
        Dataset or grain-file directory.
    gsd_format : str, optional
        Filename extension without a dot; defaults to ``'csv'``.
    gsd_str : str, optional
        Filename filter; defaults to ``'grains'``.
    return_dataframe : bool, optional
        Also read each matching file with ``pandas.read_csv``; defaults
        to False.

    Returns
    -------
    list or tuple
        Matching paths, or ``(paths, dataframes)`` when
        ``return_dataframe`` is True.

    Notes
    -----
    The search considers prediction directories under train and test,
    as well as a predictions directory directly beneath ``file_dir``.
    """

    if type(file_dir) == list:
        dirs = []
        for x in range(len(file_dir)):
            try:
                dirs += next(os.walk(Path(file_dir[x])))[1]
            except StopIteration:
                continue
    else:
        try:
            dirs = next(os.walk(Path(file_dir)))[1]
        except StopIteration:
            dirs = []

    active_file_dir = []

    if dirs:
        gsds = []

        for dir in dirs:
            if 'test' in dir:
                active_file_dir += [f'{Path(file_dir)}/test/predictions/']
            if 'train' in dir:
                active_file_dir += [f'{Path(file_dir)}/train/predictions/']
            if 'predictions' in dir:
                active_file_dir += [f'{Path(file_dir)}/predictions/']

        for path in active_file_dir:
            gsds += gsds_from_folder(path,
                                     gsd_format=gsd_format,
                                     gsd_str=gsd_str)

            if not gsds:
                active_file_dir = [file_dir]

                for path in active_file_dir:
                    gsds += gsds_from_folder(path,
                                             gsd_format=gsd_format,
                                             gsd_str=gsd_str)

    if not active_file_dir:
        gsds = []
        active_file_dir = [file_dir]

        for path in active_file_dir:
            gsds += gsds_from_folder(path,
                                     gsd_format=gsd_format,
                                     gsd_str=gsd_str)

    if return_dataframe == True:
        gsds_dfs = []
        [gsds_dfs.append(pd.read_csv(gsd)) for gsd in gsds]

        return gsds, gsds_dfs

    return gsds


def read_grains(file_path, sep=',', column_name='ell: b-axis (px)'):
    """
    Reads a grain size distribution file and returns the grain sizes.

    Parameters
    ----------
    file_path : str or Path
        Input file.
    sep : str, optional
        Field separator; defaults to a comma.
    column_name : str, optional
        Column to read; defaults to ``'ell: b-axis (px)'``.

    Returns
    -------
    numpy.ndarray
        Values from the selected column.
    """

    df = pd.read_csv(Path(file_path), sep=sep)
    grains = df[column_name].values

    return grains


def gsds_from_folder(file_path, gsd_format='csv', gsd_str='grains'):
    """
    Find grain-size files in a directory.

    Parameters
    ----------
    file_path : str or Path
        Directory to search.
    gsd_format : str, optional
        Extension without a dot; defaults to ``'csv'``.
    gsd_str : str, optional
        Filename filter; defaults to ``'grains'``.

    Returns
    -------
    list of str
        Naturally sorted matching paths.
    """

    gsds_raw = natsorted(glob(f'{Path(file_path)}/*{gsd_str}*.{gsd_format}'))
    gsds = []
    [gsds.append(gsd) for gsd in gsds_raw]

    return gsds


def read_set_unc(file_path, unc_str='_perc_uncert', file_format='txt'):
    """
    Returns a filtered list of all uncertainty files and a list of all IDs.

    Parameters
    ----------
    file_path : str or Path
        Directory to search.
    unc_str : str, optional
        Filename filter; defaults to ``'_perc_uncert'``.
    file_format : str, optional
        Extension without a dot; defaults to ``'txt'``.

    Returns
    -------
    tuple of lists
        Naturally sorted file paths and their corresponding stems.

    Notes
    -----
    If present, one subdirectory is selected, with priority
    ``predictions``, then ``train``, then ``test``. Otherwise the supplied
    directory is searched.
    """

    try:
        dirs = next(os.walk(Path(file_path)))[1]
    except StopIteration:
        dirs = []

    active_file_dir = []

    if dirs:
        if 'test' in dirs:
            active_file_dir = [f'{Path(file_path)}/test/']
        if 'train' in dirs:
            active_file_dir = [f'{Path(file_path)}/train/']
        if 'predictions' in dirs:
            active_file_dir = [f'{Path(file_path)}/predictions/']

    if not active_file_dir:
        active_file_dir = [Path(file_path)]

    mcs, ids = [], []

    for path in active_file_dir:
        mc = natsorted(glob(f'{Path(path)}/*{unc_str}*.{file_format}'))
        id_i = [Path(mc[idx]).stem for idx in range(len(mc))]
        mcs += mc
        ids += id_i

    return mcs, ids


def read_unc(path, sep=',', file_format='txt'):
    """
    Reads uncertainty file and returns a dataframe.

    Parameters
    ----------
    path : str or Path
        Input file.
    sep : str, optional
        Field separator; defaults to a comma.
    file_format : str, optional
        When ``'txt'``, transpose the loaded table; defaults to ``'txt'``.

    Returns
    -------
    pandas.DataFrame
        Table with columns ``data``, ``med``, ``uci``, and ``lci``,
        rounded to two decimal places.

    Notes
    -----
    The input file is expected to have no header and four columns corresponding
    to ``data``, ``med``, ``uci``, and ``lci``. If ``file_format`` is ``'txt'``,
    the table is transposed after reading.
    """

    df = pd.read_csv(Path(path), sep=sep, header=None)

    if file_format == 'txt':
        df = df.T

    df.columns = ['data', 'med', 'uci', 'lci']
    df = df.round(decimals=2)

    return df


def get_img_name_for_summary(file_path,
                             imgs=None,
                             p_string='_full',
                             overwrite=True):
    """
    Match summary rows to image filenames.

    Parameters
    ----------
    file_path : str or Path
        Summary CSV containing an ``'Image/Masks'`` column.
    imgs : iterable of str or Path
        Image paths to match against summary stems. Required in practice.
    p_string : str, optional
        Marker used to split each summary stem; defaults to ``'_full'``.
    overwrite : bool, optional
        Write the updated DataFrame back to the CSV; defaults to True.

    Returns
    -------
    pandas.DataFrame
        Summary with matching filenames written to ``'Image_Name'``.
    """

    df = pd.read_csv(Path(file_path))
    imgs_stem = [Path(img).stem for img in imgs]
    imgs_name = [Path(img).name for img in imgs]

    for i in range(len(df)):
        a = Path(df['Image/Masks'][i]).stem.split(p_string)[0]
        for j, b in enumerate(imgs_stem):
            if a == b:
                df.at[i, 'Image_Name'] = imgs_name[j]

    if overwrite == True:
        df.to_csv(Path(file_path), index=False)

    return df
