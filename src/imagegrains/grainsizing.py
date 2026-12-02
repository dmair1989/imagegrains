import itertools, os, math
import numpy as np
import pandas as pd
import cv2 as cv
import matplotlib.pyplot as plt

from scipy.spatial import distance
from pathlib import Path
from tqdm import tqdm
from skimage import io
from skimage.measure import label, find_contours, regionprops_table, regionprops
from scipy import stats
from natsort import natsorted
from glob import glob

from imagegrains import data_loader


def batch_grainsize(data_dir,
                    mask_format='tif',
                    mask_str='',
                    tar_dir='',
                    filters=None,
                    mute=False,
                    outline_threshold=.5,
                    calculate_IRs=True,
                    properties=[
                        'label', 'area', 'area_convex', 'perimeter_crofton',
                        'orientation', 'minor_axis_length',
                        'major_axis_length', 'centroid', 'solidity',
                        'eccentricity', 'local_centroid', 'bbox'
                    ],
                    fit_method='',
                    return_results=False,
                    save_results=True,
                    do_subfolders=False,
                    resampled=False):
    """
    Measure grains in mask files across a dataset.
    
    Parameters
    ----------
    data_dir : str or Path
        Dataset directory.
    mask_format, mask_str : str
        Mask extension and filename filter.
    tar_dir : str or Path
        Output directory; an empty value uses each dataset directory.
    filters : dict or None
        Grain-filter configuration.
    mute : bool
        Suppress selected messages.
    outline_threshold : float
        Angular tolerance in degrees for outline fitting.
    calculate_IRs : bool
        Calculate isoperimetric ratios.
    properties : list of str
        Region properties to measure.
    fit_method : str
        Optional ``'convex_hull'`` or ``'mask_outline'`` fit.
    return_results, save_results : bool
        Collect results in memory and write CSV files, respectively.
    do_subfolders : bool
        Include additional subdirectories.
    resampled : bool
        Use the resampled output location.
    
    Returns
    -------
    tuple of lists
        DataFrames, region-property lists, and mask IDs. All lists are
        empty when ``return_results`` is False.
    """

    res_grains_l, res_props_l, ids_l = [], [], []
    working_directories = data_loader.assert_work_dirs(
        data_dir, do_subfolders=do_subfolders)

    for working_directory in working_directories:
        #should be improved for next release
        check_l = natsorted(
            glob(f'{working_directory}/predictions/*.{mask_format}'))

        if len(check_l) == 0:
            check_l = natsorted(glob(f'{working_directory}/*.{mask_format}'))

        if len(check_l) > 0:
            res_grains_i, res_props_i, ids_i = grains_in_dataset(
                data_dir=working_directory,
                mask_format=mask_format,
                mask_str=mask_str,
                tar_dir=tar_dir,
                filters=filters,
                mute=mute,
                outline_threshold=outline_threshold,
                properties=properties,
                fit_method=fit_method,
                calculate_IRs=calculate_IRs,
                return_results=return_results,
                save_results=save_results,
                resampled=resampled)

            if return_results == True:
                for grains, props, id in zip(res_grains_i, res_props_i, ids_i):
                    res_grains_l.append(grains)
                    res_props_l.append(props)
                    ids_l.append(id)
            working_directory = None
        else:
            continue

    return res_grains_l, res_props_l, ids_l


def grains_in_dataset(inp_list=None,
                      data_dir=None,
                      mask_format='tif',
                      mask_str='',
                      tar_dir='',
                      filters=None,
                      mute=False,
                      outline_threshold=.5,
                      calculate_IRs=True,
                      properties=[
                          'label', 'area', 'area_convex', 'perimeter_crofton',
                          'orientation', 'minor_axis_length',
                          'major_axis_length', 'solidity', 'eccentricity',
                          'centroid', 'local_centroid'
                      ],
                      fit_method='',
                      return_results=False,
                      save_results=True,
                      image_res=None,
                      set_id=None,
                      resampled=False):
    """
    Measure grains in selected mask files.
    
    Parameters
    ----------
    inp_list : list or None
        Explicit mask paths; otherwise search ``data_dir``.
    data_dir : str or Path
        Directory searched for masks and used for default output paths.
    mask_format, mask_str : str
        Mask extension and filename filter.
    tar_dir : str or Path
        Optional CSV output directory.
    filters : dict or None
        Grain-filter configuration.
    mute : bool
        Suppress selected messages.
    outline_threshold : float
        Angular tolerance in degrees for outline fitting.
    calculate_IRs : bool
        Calculate isoperimetric ratios.
    properties : list of str
        Region properties to measure.
    fit_method : str
        Optional ``'convex_hull'`` or ``'mask_outline'`` fit.
    return_results, save_results : bool
        Collect results and write CSV files, respectively.
    image_res : list or None
        Per-file resolution values passed to ``grains_from_masks``.
    set_id : str or None
        Progress-display identifier.
    resampled : bool
        Write default outputs directly under ``data_dir``.
    
    Returns
    -------
    tuple of lists
        DataFrames, region-property lists, and mask stems. Lists are
        empty when ``return_results`` is False.
    
    Notes
    -----
    Files whose stems lack ``pred``, ``preds``, ``mask``, or ``masks``
    are skipped.
    """

    if not inp_list:
        file_list = natsorted(
            glob(f'{Path(data_dir)}/*{mask_str}*.{mask_format}'))
        if not file_list:
            file_list = natsorted(
                glob(f'{Path(data_dir)}/predictions/*{mask_str}*.{mask_format}'
                     ))
    else:
        file_list = inp_list

    if not set_id and not inp_list:
        set_id = str(data_dir)
    elif set_id:
        set_id = set_id
    else:
        set_id = 'Unknown dataset'

    res_grains, res_props, ids = [], [], []

    for idx in tqdm(range(len(file_list)),
                    desc=str(set_id),
                    unit='file',
                    colour='MAGENTA',
                    position=0,
                    leave=True):
        file_id = Path(file_list[idx]).stem

        if not any(x in file_id for x in ['pred', 'preds', 'mask', 'masks']):
            if idx == 0 and mute == False:
                print('Skipping tif file that is no grain mask')
            continue
        else:
            masks = label(io.imread(str(file_list[idx])))
            if image_res:
                image_res_i = image_res[idx]
            else:
                image_res_i = []
            props_df, props = grains_from_masks(
                masks,
                filters=filters,
                outline_threshold=outline_threshold,
                mute=mute,
                properties=properties,
                file_id=file_id,
                image_res=image_res_i,
                fit_method=fit_method,
                calculate_IRs=calculate_IRs)

            if save_results == True:
                if tar_dir:
                    os.makedirs(Path(tar_dir), exist_ok=True)
                    filepath = Path(f'{Path(tar_dir)}/{file_id}_grains.csv')
                else:
                    if resampled == True:
                        out_path = f'{Path(data_dir)}'
                    else:
                        out_path = f'{Path(data_dir)}/predictions/'
                    os.makedirs(out_path, exist_ok=True)
                    filepath = Path(f'{out_path}/{file_id}_grains.csv')
                props_df.to_csv(filepath)

            if return_results == True:
                res_grains.append(props_df), res_props.append(
                    props), ids.append(file_id)

    return res_grains, res_props, ids


def grains_from_masks(masks,
                      filters=None,
                      mute=False,
                      outline_threshold=.5,
                      fit_method='',
                      image_res=None,
                      file_id='',
                      calculate_IRs=True,
                      properties=[
                          'label', 'area', 'area_convex', 'perimeter_crofton',
                          'orientation', 'minor_axis_length',
                          'major_axis_length', 'centroid', 'local_centroid',
                          'solidity', 'eccentricity'
                      ]):
    """
    Measure region properties and optional fitted axes for one mask.
    
    Parameters
    ----------
    masks : numpy.ndarray
        Labeled mask image.
    filters : dict or None
        Grain-filter configuration.
    mute : bool
        Suppress selected messages.
    outline_threshold : float
        Angular tolerance in degrees for outline fitting.
    fit_method : str
        Optional ``'convex_hull'`` or ``'mask_outline'`` fit.
    image_res : float or None
        Resolution multiplier used for scaled axis columns.
    file_id : str
        Identifier used in messages.
    calculate_IRs : bool
        Add isoperimetric ratios.
    properties : list of str
        Region properties to measure.
    
    Returns
    -------
    tuple
        Grain-property DataFrame and list of scikit-image region properties.
    
    """

    _, num = label(masks, return_num=True)

    if mute == False:
        print(file_id, ':', str(num), ' grains found')

    if filters and num > 0:
        res_, masks = filter_grains(labels=masks,
                                    properties=properties,
                                    filters=filters,
                                    mask=masks)
        if mute == False:
            print(f'{len(res_)} grains after filtering')

    props = regionprops(masks)
    props_df = pd.DataFrame(regionprops_table(masks, properties=properties))

    if any(x in fit_method for x in ['convex_hull', 'mask_outline']):
        if mute == False:
            print('Fitting axes...')
        a_list, b_list, a_coords, b_coords = fit_grain_axes(
            props,
            method=fit_method,
            outline_threshold=outline_threshold,
            mute=mute)
        fit_res = [a_list, b_list, a_coords, b_coords]
        _, props_df = compile_ax_stats(masks,
                                       props=props,
                                       fit_res=fit_res,
                                       properties=properties,
                                       mute=mute,
                                       file_id=file_id)
    else:
        props_df = props_df

    if image_res:
        props_df[
            'ell: b-axis (mm)'] = props_df['minor_axis_length'] * image_res
        props_df[
            'ell: a-axis (mm)'] = props_df['major_axis_length'] * image_res

        if props_df['mask outline: b axis (px)']:
            props_df['mask outline: b axis (mm)'] = props_df[
                'mask outline: b axis (px)'] * image_res
            props_df['mask outline: a axis (mm)'] = props_df[
                'mask outline: a axis (px)'] * image_res

        if props_df['convex hull: b axis (px)']:
            props_df['convex hull: b axis (mm)'] = props_df[
                'convex hull: b axis (px)'] * image_res
            props_df['convex hull: a axis (mm)'] = props_df[
                'convex hull: a axis (px)'] * image_res

    #some data cleaning
    try:
        props_df = props_df.rename(
            columns={
                'minor_axis_length': 'ell: b-axis (px)',
                'major_axis_length': 'ell: a-axis (px)',
                'centroid-0': 'centerpoint y',
                'centroid-1': 'centerpoint x',
                'local_centroid-0': 'local centerpoint y',
                'local_centroid-1': 'local centerpoint x',
                'bbox-0': 'bbox y1',
                'bbox-1': 'bbox x1',
                'bbox-2': 'bbox y2',
                'bbox-3': 'bbox x2',
                'solidity': 'convexity'
            })

    except:
        print('Modified DataFrame structure - check results.')

    if calculate_IRs == True:
        props_df = isoperimetric_ratios(props_df,
                                        return_IR=True,
                                        return_IRn=True)

    if 'orientation' in properties:
        props_df['b axis azimuth (deg)'] = orientation_to_azimuth(
            props_df['orientation'])

    return props_df, props


def isoperimetric_ratios(res_grains,
                         perimeter='perimeter_crofton',
                         return_IR=True,
                         return_IRn=False):
    """
    Add isoperimetric ratios to a grain-property DataFrame.
    
    Parameters
    ----------
    res_grains : pandas.DataFrame
        Grain properties, including area and ellipse axes in pixels.
    perimeter : str
        Perimeter column; defaults to ``'perimeter_crofton'``. An empty
        value selects an available perimeter column.
    return_IR, return_IRn : bool
        Add the ordinary and normalized ratios, respectively. Defaults
        are True and False.
    
    Returns
    -------
    pandas.DataFrame or None
        The modified input DataFrame, or None if the perimeter is absent.
    
    Notes
    -----
    Normalized values can exceed one for some grain approximations.
    """

    if not perimeter:
        perimeter = 'perimeter_crofton' if 'perimeter_crofton' in res_grains.columns else 'perimeter'

    if perimeter in res_grains.columns:
        pass
    else:
        print('>> No perimeter in properties.')
        return
    a = np.round(res_grains['ell: a-axis (px)'], 2)
    b = np.round(res_grains['ell: b-axis (px)'], 2)

    ir = (4 * np.pi * res_grains['area']) / np.round(res_grains[perimeter],
                                                     2)**2
    h = (a - b)**2 / (a + b)**2
    ir_t = (4 * np.pi * (np.pi * a * b)) / (np.pi * (a + b) *
                                            (1 + (3 * h) /
                                             (10 + np.sqrt(4 - 3 * h))))**2
    ir_n = ir / ir_t

    if return_IR == True:
        res_grains['IR'] = np.round(ir, 2)

    if return_IRn == True:
        res_grains['IRn'] = np.round(ir_n, 2)

    return res_grains


def compile_ax_stats(grains,
                     props=None,
                     fit_res=None,
                     fit_method='convex_hull',
                     padding_size=2,
                     outline_threshold=.5,
                     export_results=True,
                     mute=False,
                     properties=[
                         'label', 'area', 'area_convex', 'perimeter_crofton',
                         'orientation', 'minor_axis_length',
                         'major_axis_length', 'solidity', 'eccentricity',
                         'centroid', 'local_centroid', 'bbox'
                     ],
                     file_id=None):
    """
    Combine region properties with fitted-axis results.
    
    Parameters
    ----------
    grains : numpy.ndarray
        Labeled mask image.
    props : list or None
        Region properties; calculated from ``grains`` when absent.
    fit_res : sequence or None
        A-axis lengths, B-axis lengths, A-axis points, and B-axis points.
    fit_method : str
        Fit type; defaults to ``'convex_hull'``.
    padding_size : int
        Padding passed to an attempted fit.
    outline_threshold : float
        Angular tolerance in degrees.
    export_results : bool
        Request a property DataFrame; defaults to True.
    mute : bool
        Suppress selected fitting messages.
    properties : list of str
        Intended region-property selection.
    file_id : str or None
        Identifier used in fitting messages.
    
    Returns
    -------
    tuple
        Region properties followed by the property DataFrame.
    
    Notes
    -----
    The function requires suitable fitted results for the selected method.
    """

    if not props:
        props = regionprops(grains)

    if export_results == True:
        props_df = pd.DataFrame(regionprops_table(grains),
                                properties=properties)

    if not fit_method:
        print('Fitted axes not found: Attempting axes fit for', fit_method,
              '...')
        a_list, b_list, a_coords, b_coords = fit_grain_axes(
            props,
            method=fit_method,
            padding_size=padding_size,
            outline_threshold=outline_threshold,
            mute=mute,
            file_id=file_id)

    elif fit_res:
        a_list, b_list, a_coords, b_coords = fit_res[0], fit_res[1], fit_res[
            2], fit_res[3]

    else:
        print('error')

    if fit_method == 'mask_outline':
        props_df['mask outline: b axis (px)'] = b_list
        props_df['mask outline: a axis (px)'] = a_list
        props_df['mask outline: local points for a'] = a_coords
        props_df['mask outline: local points for b'] = b_coords

    if fit_method == 'convex_hull':
        props_df['convex hull: b axis (px)'] = b_list
        props_df['convex hull: a axis (px)'] = a_list
        props_df['convex hull: local points for a'] = a_coords
        props_df['convex hull: local points for b'] = b_coords

    return props, props_df


def ell_stats(masks,
              export_results=True,
              properties=[
                  'label', 'area', 'area_convex', 'perimeter_crofton',
                  'orientation', 'minor_axis_length', 'major_axis_length',
                  'solidity', 'eccentricity', 'centroid', 'local_centroid',
                  'bbox'
              ]):
    """
    Extract region properties from a labeled mask.
    
    Parameters
    ----------
    masks : numpy.ndarray
        Labeled mask image.
    export_results : bool
        Also construct a DataFrame; defaults to True.
    properties : list of str
        Intended region-property selection.
    
    Returns
    -------
    list or tuple
        Region properties alone, or region properties and a DataFrame
        when export is requested.
    """
    props = regionprops(masks)
    if export_results == True:
        props_df = pd.DataFrame(regionprops_table(masks),
                                properties=properties)
        return props, props_df
    else:
        return props


def fit_grain_axes(props,
                   method='convex_hull',
                   padding=True,
                   padding_size=2,
                   outline_threshold=.5,
                   c_threshold=.5,
                   mute=False,
                   file_id=None):
    """
    Fit axes to each region's convex hull or mask outline.
    
    Parameters
    ----------
    props : list
        Scikit-image region-property objects.
    method : str
        ``'convex_hull'`` or ``'mask_outline'``; defaults to the former.
    padding : bool
        Pad each region before contour extraction.
    padding_size : int
        Border width in pixels.
    outline_threshold : float
        Initial angular tolerance in degrees for the B-axis.
    c_threshold : float
        Contour level passed to scikit-image.
    mute : bool
        Suppress selected messages.
    file_id : str or None
        Identifier used in messages.
    
    Returns
    -------
    tuple of lists
        A-axis lengths, B-axis lengths, A-axis endpoint pairs, and
        B-axis endpoint pairs.
    """
    a_list, a_coords, b_list, b_coords = [], [], [], []
    counter_l = 0
    for _idx, props in enumerate(props):
        if method == 'convex_hull':
            mask = props.convex_image
        if method == 'mask_outline':
            mask = props.image
        if padding == True:
            mask = image_padding(mask, padding_size)
        outline = contour_grain(mask, c_threshold)
        a_ax, a_points, b_ax, b_points, counter = get_axes(
            outline,
            outline_threshold=outline_threshold,
            _idx=_idx,
            mute=mute,
            file_id=file_id)
        a_list.append(a_ax), a_coords.append(a_points)
        b_list.append(b_ax), b_coords.append(b_points)
        counter_l += counter
    result = [a_list, b_list, a_coords, b_coords, counter_l]
    counter_res = result[4]
    if counter_res > 0 and mute == False:
        print(file_id, 'Number of grains with irregular/small shape:',
              counter_res)
    return result[0], result[1], result[2], result[3]


def image_padding(grain_img, padding_size=2):
    """
    Pad a grain image with a zero-valued border.
    
    Parameters
    ----------
    grain_img : numpy.ndarray
        Image to pad.
    padding_size : int
        Border width on each side; defaults to 2.
    
    Returns
    -------
    numpy.ndarray
        Padded integer image.
    """

    grain_img_pad = cv.copyMakeBorder(grain_img.astype(int), padding_size,
                                      padding_size, padding_size, padding_size,
                                      cv.BORDER_CONSTANT, (0, 0, 0))

    return grain_img_pad


def contour_grain(grain_img, c_threshold=.5):
    """
    Extract contours from a grain image.
    
    Parameters
    ----------
    grain_img : numpy.ndarray
        Grain image.
    c_threshold : float
        Contour level; defaults to 0.5.
    
    Returns
    -------
    list of numpy.ndarray
        Contours returned by ``skimage.measure.find_contours``.
    """

    contours = find_contours(grain_img, c_threshold)

    return contours


def get_axes(outline,
             counter=0,
             outline_threshold=0.05,
             _idx=0,
             mute=False,
             file_id=None):
    """
    Find an A-axis and an approximately perpendicular B-axis.
    
    Parameters
    ----------
    outline : list of numpy.ndarray
        Contours; the first contour is used.
    counter : int
        Initial irregular-grain count.
    outline_threshold : float
        Initial angular tolerance in degrees.
    _idx : int
        Grain index used in messages.
    mute : bool
        Suppress irregular-grain messages.
    file_id : str or None
        Identifier used in messages.
    
    Returns
    -------
    tuple
        A-axis length and endpoints, B-axis length and endpoints, and
        the updated irregular-grain count.
    
    Notes
    -----
    The B-axis tolerance is increased when no qualifying pair is found.
    """

    a_ax, a_points = get_a_axis(outline)
    a_norm = (a_points[1] - a_points[0]) / a_ax
    b_ax, b_points = iterate_b(outline, a_norm, outline_threshold)
    if b_ax == 0:
        counter += 1

    while b_ax == 0:
        outline_threshold = outline_threshold + .5
        b_ax, b_points = iterate_b(outline, a_norm, outline_threshold)
        if b_ax == 0 and outline_threshold > 5:
            if mute == False:
                print(
                    file_id,
                    '! Irregular grain skipped - check shape of grain @index:',
                    _idx)
            break

    return a_ax, a_points, b_ax, b_points, counter


def get_a_axis(outline):
    """
    Find the longest pairwise distance on the first contour.
    
    Parameters
    ----------
    outline : list of numpy.ndarray
        Contours containing coordinate pairs.
    
    Returns
    -------
    tuple
        Maximum distance and its two contour endpoints.
    """

    dist_matrix = distance.cdist(outline[0], outline[0],
                                 'euclidean')  #easy and fast
    a_ax = np.max(dist_matrix)
    max_keys = np.where(dist_matrix == np.amax(dist_matrix))
    a_points = [outline[0][max_keys[0][0]], outline[0][max_keys[0][1]]]

    return a_ax, a_points


def orientation_to_azimuth(orientations):
    """
    Convert scikit-image region orientations to azimuths.
    
    Parameters
    ----------
    orientations : array-like
        Region orientations in radians.
    
    Returns
    -------
    numpy.ndarray
        Azimuths in degrees, calculated as ``(90 - degrees) % 360``.
    """
    orientations = np.asarray(orientations)
    angle_deg = np.degrees(orientations)
    azimuths = (90 - angle_deg) % 360

    return azimuths


def iterate_b(outline, a_norm, outline_threshold=0.05):
    """
    Find the longest contour chord approximately perpendicular to an A-axis.
    
    Parameters
    ----------
    outline : list of numpy.ndarray
        Contours; the first contour is used.
    a_norm : array-like
        Normalized A-axis direction.
    outline_threshold : float
        Angular tolerance in degrees; defaults to 0.05.
    
    Returns
    -------
    tuple
        B-axis length and endpoint pair. Returns zero and an empty list
        if no pair meets the angular criterion.
    """

    b_ax = 0
    b_points = []

    for a, b in itertools.combinations(np.array(outline[0]), 2):
        current_distance = math.dist(a, b)
        # for python < 3.8 use: current_distance = np.linalg.norm(a-b)
        if current_distance != 0:  #catch zero distances
            b_norm = (b - a) / current_distance
            dot_p = np.dot(b_norm, a_norm)
            if dot_p > -1 and dot_p < 1:  #catch bad cos values
                angle = np.degrees(np.arccos(dot_p))
                if angle > 90 - outline_threshold and angle < 90 + outline_threshold:
                    if current_distance > b_ax:
                        b_ax = current_distance
                        b_points = [a, b]

    return b_ax, b_points


def batch_outline(labels,
                  imgs,
                  tar_dir='',
                  prop_l=None,
                  padding=True,
                  padding_size=2,
                  mute=True,
                  file_id='',
                  elements=[
                      'binary_mask', 'image_slice', 'image_masked',
                      'mask_outline'
                  ]):
    """
    Export grain elements for paired label and image files.
    
    Parameters
    ----------
    labels, imgs : iterable
        Corresponding mask and image paths, paired using ``zip``.
    tar_dir : str or Path
        Output directory passed to ``export_grain_outline``. An empty
        value uses ``grain outlines`` in the current working directory.
    prop_l : list or None
        Optional region-property lists corresponding to the inputs.
    padding : bool
        Pad grain masks before contour extraction.
    padding_size : int
        Border width in pixels.
    mute : bool
        Suppress selected messages.
    file_id : str
        Accepted but replaced with each image's stem.
    elements : list of str
        Elements to export.
    
    Returns
    -------
    None
    """

    for id_x, (lbl, img) in enumerate(zip(labels, imgs)):
        file_id = Path(img).stem
        img = io.imread(str(img))
        lbl = io.imread(str(lbl))

        if not prop_l:
            props = None
        else:
            props = prop_l[id_x]

        export_grain_outline(lbl,
                             img=img,
                             props=props,
                             tar_dir=tar_dir,
                             padding=padding,
                             padding_size=padding_size,
                             mute=mute,
                             file_id=file_id,
                             elements=elements)


def export_grain_outline(masks,
                         img=None,
                         props=None,
                         method='mask_outline',
                         tar_dir='',
                         padding=True,
                         padding_size=2,
                         mute=False,
                         file_id='',
                         plot_summary=False,
                         elements=[
                             'binary_mask', 'image_slice', 'image_masked',
                             'mask_outline'
                         ]):
    """
    Export per-grain masks, image crops, and outline coordinates.
    
    Parameters
    ----------
    masks : numpy.ndarray
        Labeled mask image.
    img : numpy.ndarray
        Corresponding image; used to extract crops.
    props : list or None
        Region properties; computed from ``masks`` when absent.
    method : str
        ``'mask_outline'`` or ``'convex_hull'``.
    tar_dir : str or Path
        Parent output directory. An empty value uses ``grain outlines``
        in the current working directory.
    padding : bool
        Pad masks before extracting contours.
    padding_size : int
        Border width in pixels.
    mute : bool
        Suppress selected messages.
    file_id : str
        Output identifier; a random identifier is generated when empty.
    plot_summary : bool
        Add grain overlays and contours to the current plot.
    elements : list of str
        Select from ``'binary_mask'``, ``'image_slice'``,
        ``'image_masked'``, and ``'mask_outline'``.
    
    Returns
    -------
    None
        Selected files are written under the identifier directory.
    
    """
    if not file_id:
        if mute == False:
            print('No ID given: Generating random ID...')
        file_id = str(np.random.randint(1000, 2000))

    if tar_dir != '':
        tar_dir = str(Path(tar_dir).as_posix())
    else:
        tar_dir = str(Path.cwd().joinpath('grain outlines'))

    tar_dir = f'{tar_dir}/{file_id}/'
    os.makedirs(tar_dir, exist_ok=True)

    if not props:
        if mute == False:
            print('No regionprops found: Finding grains...')
        props = regionprops(masks)

    for _, props_i in enumerate(props):
        if method == 'convex_hull':
            mask = props_i.convex_image
        if method == 'mask_outline':
            mask = props_i.image
        if padding == True:
            mask = image_padding(mask, padding_size)
            contours = contour_grain(mask)
        else:
            contours = contour_grain(mask)

        miny, minx, maxy, maxx = props_i.bbox
        image_slice = img[props_i.slice].copy()

        if 'binary_mask' in elements:
            io.imsave(
                f'{Path(tar_dir)}/{file_id}_{props_i.label}_binary_mask.tif',
                mask)

        if 'image_slice' in elements:
            io.imsave(
                f'{Path(tar_dir)}/{file_id}_{props_i.label}_image_slice.png',
                image_slice)

        if 'image_masked' in elements:
            image_slice[props_i.image == 0] = 255
            io.imsave(
                f'{Path(tar_dir)}/{file_id}_{props_i.label}_image_masked.png',
                image_slice)

        if 'mask_outline' in elements:
            x, y = [], []
            for contour in contours:
                x.append(contour[:, 1])
                y.append(contour[:, 0])

            x_arr, y_arr = [], []

            for xi, yi in zip(x[0], y[0]):
                x_arr.append(xi)
                y_arr.append(yi)

            df = pd.DataFrame({'x': x_arr, 'y': y_arr})
            df.to_csv(
                f'{tar_dir}/{file_id}_{str(props_i.label)}_mask_outline.csv',
                index=False)

        if plot_summary == True:
            plt.imshow(image_slice, extent=[minx, maxx, maxy, miny])
            mask_image = np.ma.masked_where(mask == 0, mask)
            plt.imshow(mask_image, extent=[minx, maxx, maxy, miny], alpha=.5)
            plt.axis('off')

            #notice the different coordinate systems
            # coordinates returned by skimage.find_contours()  always lie at array cell center (.5!) https://scikit-image.org/docs/0.16.x/api/skimage.measure.html#skimage.measure.find_contours
            if padding == False:
                for contour in contours:
                    plt.plot(contour[:, 1] - .5 + minx,
                             contour[:, 0] - .5 + miny,
                             '-c',
                             linewidth=1.5)
            else:
                for contour in contours:
                    plt.plot(contour[:, 1] - (padding_size - .5) + minx,
                             contour[:, 0] - (padding_size - .5) + miny,
                             '-c',
                             linewidth=1.5)


def filter_grains(labels, properties, filters, mask, mute=True):
    """
    Filter labeled grains by edge position and minor-axis length.
    
    Parameters
    ----------
    labels : numpy.ndarray
        Labeled image used to calculate properties.
    properties : list of str
        Region properties, including those required by enabled filters.
    filters : dict
        ``'edge'`` and ``'px_cutoff'`` entries, each containing an
        enabled flag and threshold.
    mask : numpy.ndarray
        Mask modified in place to remove rejected labels.
    mute : bool
        Suppress selected messages; defaults to True.
    
    Returns
    -------
    tuple or None
        Filtered property DataFrame and modified mask; None for an
        empty mask.
    """

    if not labels.any():
        filtered = []

    if not mask.any():
        filtered = []
    else:
        grains = regionprops_table(labels, properties=properties)
        grains_df = pd.DataFrame(grains)

        if mute == False:
            print(len(grains_df), ' grains found')

        if filters['edge'][0] == True:
            """Filter edges based on centroid location"""
            w, l = labels.shape
            edge = filters['edge'][1]
            filtered = grains_df[grains_df['centroid-0'] > w * edge]
            filtered = filtered[filtered['centroid-0'] < w * (1 - edge)]
            filtered = filtered[filtered['centroid-1'] > l * edge]
            filtered = filtered[filtered['centroid-1'] < l * (1 - edge)]
        else:
            filtered = grains_df

        if filters['px_cutoff'][0] == True:
            """Filter by b-axis length """
            filtered = filtered[filtered['minor_axis_length'] >
                                filters['px_cutoff'][1]]
        else:
            filtered = filtered

        bad_grains = [
            x for x in grains_df['label'].values
            if x not in filtered['label'].values
        ]

        if mute == False:
            print(len(filtered), ' grains after filtering')

        for lbx in bad_grains:
            mask[labels == lbx] = 0

        return filtered, mask


def resample_masks(masks,
                   filters=None,
                   method='wolman',
                   grid_size=None,
                   edge_offset=None,
                   n_rand=100,
                   mute=False,
                   snapping=''):
    """
    Keep grains sampled at grid, random, or center points.

    Parameters
    ----------
    masks : numpy.ndarray
        Labeled mask image.
    filters : dict or None
        When supplied, its ``'edge'`` value determines the edge offset.
    method : str
        ``'wolman'``, ``'random'``, or ``'centerpoint'``.
    grid_size : int or None
        Grid spacing; defaults to approximately one-twelfth of the width.
    edge_offset : float or None
        Fractional edge offset when filters are absent.
    n_rand : int
        Number of random points; defaults to 100.
    mute : bool
        Suppress selected messages.
    snapping : str
        ``'nearest_outline'`` enables snapping for empty points.

    Returns
    -------
    tuple
        Resampled mask and the generated coordinates. For
        ``'centerpoint'``, coordinates are scalar row and column indices
        calculated as ``(height // 2, width // 2)``.
    """

    w, h = masks.shape[0], masks.shape[1]

    if mute == False:
        print('image shape:', h, 'x', w)

    lbs = masks

    if filters:
        edge_offset = filters['edge'][1]
    elif edge_offset:
        edge_offset = edge_offset
    else:
        edge_offset = .1

    kept_grains = []
    #grid resampling
    zero_nodes = []

    if method == 'wolman':
        if grid_size:
            grid_size = grid_size
        else:
            grid_size = np.round(h / 12)
        x_coords = np.round(
            np.arange((0 + w * edge_offset), (w - w * edge_offset), grid_size))
        y_coords = np.round(
            np.arange((0 + h * edge_offset), (h - h * edge_offset),
                      (grid_size)))

        if mute == False:
            print('number of Wolman nodes:', len(y_coords), 'x', len(x_coords))

        xx, yy = np.meshgrid(x_coords, y_coords)

        for ii in range(len(yy)):
            for ki in range(len(xx[0])):
                x = xx[ii][ki]
                y = yy[ii][ki]
                a = lbs[(x - 1).astype(int):x.astype(int),
                        (y - 1).astype(int):y.astype(int)]
                kept_grains.append(a[0][0])

                if a[0][0] == 0:
                    zero_nodes.append((x, y))

    #random resampling
    if method == 'random':
        xx = np.random.randint((0 + w * edge_offset), (w - w * edge_offset),
                               n_rand)
        yy = np.random.randint((0 + h * edge_offset), (h - h * edge_offset),
                               n_rand)

        if mute == False:
            print('number of resampling points:', len(yy))

        for ii in range(len(yy)):
            a = lbs[(xx[ii] - 1).astype(int):xx[ii].astype(int),
                    (yy[ii] - 1).astype(int):yy[ii].astype(int)]
            kept_grains.append(a[0][0])
            if a[0][0] == 0:
                zero_nodes.append((xx[ii], yy[ii]))
    #centerpoint resampling

    if method == 'centerpoint':
        xx, yy = w // 2, h // 2

        if mute == False:
            print(f'keeping only grains at {xx},{yy}.')
        kept_grains.append(lbs[xx][yy])

        if lbs[xx][yy] == 0:
            zero_nodes.append((xx, yy))
    grains_df = pd.DataFrame(
        regionprops_table(masks, properties=['label', 'coords']))
    #use nearest grain for empty nodes (optional)

    if snapping == 'nearest_outline':
        best_label = None

        if mute == False:
            print(f'Snapping to: {snapping}.')
        zero_nodes = np.array(zero_nodes)
        snap_grains = []

        for node in zero_nodes:
            dist2 = (h + w) * 2
            for row in range(len(grains_df)):
                nodes = np.array(grains_df['coords'][row])
                if len(nodes) < 16:
                    continue
                else:
                    nodes = np.asarray(nodes)
                    deltas = nodes - node
                    dist = np.einsum('ij,ij->i', deltas, deltas)
                    if dist.min() < dist2:
                        dist2 = dist.min()
                        best_label = grains_df['label'][row]
            if not best_label:
                continue
            else:
                snap_grains.append(best_label)
        kept_grains += snap_grains
    #remove grains

    bad_grains = [x for x in grains_df['label'] if x not in kept_grains]
    resampled = masks.copy()

    for lb in range(len(bad_grains)):
        resampled[lbs == bad_grains[lb]] = 0

    return resampled, xx, yy


def apply_length_cutoff(gsd, cutoff):
    """
    Remove grain-size values below a cutoff.
    
    Parameters
    ----------
    gsd : array-like
        Grain-size values.
    cutoff : float
        Minimum retained value, in the same units as ``gsd``.
    
    Returns
    -------
    numpy.ndarray
        Values greater than or equal to the cutoff.
    """

    a = len(gsd)
    gsd = np.delete(gsd, np.where(gsd < cutoff))
    b = len(gsd)

    if a - b != 0:
        print(a - b, ' entries dropped')

    return gsd


def re_scale_dataset(data_path,
                     resolution=None,
                     camera_parameters=None,
                     gsd_format='csv',
                     gsd_str='grains',
                     return_results=False,
                     save_gsds=True,
                     tar_dir=''):
    """
    Re-scale grain-size files found in a dataset.

    Parameters
    ----------
    data_path : str or Path
        Dataset directory.
    resolution : float or list, optional
        Shared or per-file resolution in millimeters per pixel.
    camera_parameters : list or None
        Per-file camera-parameter dictionaries.
    gsd_format, gsd_str : str
        Extension and filename filter used to find grain-size files.
    return_results : bool
        Return scaled DataFrames from ``scale_grains``.
    save_gsds : bool
        Write scaled CSV files.
    tar_dir : str or Path
        Optional output directory.

    Returns
    -------
    list
        One result per processed file. Entries are empty lists when
        ``return_results`` is False.

    Notes
    -----
    Files whose paths already contain ``'_re_scaled'`` are skipped.
    """

    data_path = str(Path(data_path).as_posix())
    gsds = data_loader.load_grain_set(data_path,
                                      gsd_format=gsd_format,
                                      gsd_str=gsd_str)
    rescaled_l = []

    for idx, gsd in enumerate(gsds):
        try:
            df = pd.read_csv(gsd, index_col='Unnamed: 0')
        except:
            df = pd.read_csv(gsd)

        if type(resolution) == list:
            resolution_i = resolution[idx]
        else:
            resolution_i = resolution

        if camera_parameters:
            camera_parameters_i = camera_parameters[idx]
        else:
            camera_parameters_i = []

        if not '_re_scaled' in gsd:
            rescaled_df = scale_grains(df,
                                       resolution=resolution_i,
                                       camera_parameters=camera_parameters_i,
                                       gsd_path=gsd,
                                       return_results=return_results,
                                       save_gsds=save_gsds,
                                       tar_dir=tar_dir)
            rescaled_l.append(rescaled_df)

    return rescaled_l


def scale_grains(
        df,
        resolution='',
        file_id='',
        gsd_path='',
        camera_parameters={
            'image_distance_m': None,
            'focal_length_mm': None,
            'sensorH_mm': None,
            'sensorW_mm': None,
            'pixelsW': None,
            'pixelsH': None
        },
        return_results=False,
        save_gsds=True,
        tar_dir=''):
    """
    Add re-scaled axis columns to a grain-property DataFrame.
    
    Parameters
    ----------
    df : pandas.DataFrame
        Grain properties; modified in place.
    resolution : float
        Millimeters per pixel. If false, camera parameters are used.
    file_id : str
        Output identifier; otherwise derived from ``gsd_path``.
    gsd_path : str or Path
        Source path used for the identifier and default output directory.
    camera_parameters : dict
        Camera distance, focal length, sensor dimensions, and pixel
        dimensions used to calculate resolution.
    return_results : bool
        Return the DataFrame instead of an empty list.
    save_gsds : bool
        Write a scaled CSV.
    tar_dir : str or Path
        Optional output directory.
    
    Returns
    -------
    pandas.DataFrame or list
        Modified DataFrame when requested; otherwise an empty list.
    
    Notes
    -----
    Provide a usable resolution or camera-parameter dictionary. When
    saving without ``tar_dir``, the default parent directory is derived
    from ``gsd_path`` only when ``file_id`` is empty.
    """

    if not file_id:
        try:
            file_id = Path(gsd_path).stem
            parent_dir = str(Path(gsd_path).parent)
            parent_dir = str(Path(parent_dir).as_posix())
        except ValueError:
            print('Neither file_id nor gsd_path were provided')

    if resolution:
        resolution = resolution
    elif camera_parameters['image_distance_m']:
        height_m = camera_parameters['image_distance_m']
        focal_length_mm = camera_parameters['focal_length_mm']
        sensorH_mm = camera_parameters['sensorH_mm']
        sensorW_mm = camera_parameters['sensorW_mm']
        pixelsW = camera_parameters['pixelsW']
        pixelsH = camera_parameters['pixelsH']
        resolution = calculate_camera_res(focal_length_mm, height_m,
                                          sensorH_mm, sensorW_mm, pixelsH,
                                          pixelsW)

    try:
        df['ell: a-axis (mm)'] = df['ell: a-axis (px)'] * resolution
        df['ell: b-axis (mm)'] = df['ell: b-axis (px)'] * resolution
    except KeyError:
        pass

    try:
        df['mask outline: a axis (mm)'] = df[
            'mask outline: a axis (px)'] * resolution
        df['mask outline: b axis (mm)'] = df[
            'mask outline: b axis (px)'] * resolution
    except KeyError:
        pass

    try:
        df['convex hull: a axis (mm)'] = df[
            'convex hull: a axis (px)'] * resolution
        df['convex hull: b axis (mm)'] = df[
            'convex hull: b axis (px)'] * resolution
    except KeyError:
        pass

    if save_gsds == True:
        if tar_dir != '':
            tar_dir = str(Path(tar_dir).as_posix())
            os.makedirs(Path(tar_dir), exist_ok=True)
            df.to_csv(f'{tar_dir}/{str(file_id)}_re_scaled.csv',
                      sep=',',
                      index=False)
        else:
            df.to_csv(f'{parent_dir}/{str(file_id)}_re_scaled.csv',
                      sep=',',
                      index=False)

    if return_results == False:
        df = []
    return df


def calculate_camera_res(focal_length_mm, height_m, sensorH_mm, sensorW_mm,
                         pixelsH, pixelsW):
    """
    Estimate average ground resolution from camera geometry.
    
    Parameters
    ----------
    focal_length_mm : float
        Focal length in millimeters.
    height_m : float
        Camera distance in meters.
    sensorH_mm, sensorW_mm : float
        Sensor dimensions in millimeters.
    pixelsH, pixelsW : int
        Image height and width in pixels.
    
    Returns
    -------
    float
        Mean horizontal and vertical resolution in millimeters per pixel,
        rounded to four decimal places.
    """

    fovH_m = (sensorH_mm / focal_length_mm) * height_m
    fovW_m = (sensorW_mm / focal_length_mm) * height_m
    x_res, y_res = np.round(fovH_m * 1000 / pixelsH,
                            4), np.round(fovW_m * 1000 / pixelsW, 4)
    average_res = np.round(np.mean([x_res, y_res]), 4)

    return average_res


def dataset_object_size(gsds, tar_dir='', save_results=True):
    """
    Summarize ellipse B-axis sizes for grain-size files.
    
    Parameters
    ----------
    gsds : list
        Grain-size CSV paths.
    tar_dir : str or Path
        Directory for the optional summary CSV.
    save_results : bool
        Write ``dataset_object_size.csv``; defaults to True.
    
    Returns
    -------
    pandas.DataFrame
        File ID and minimum, maximum, median, and mean B-axis size in pixels.
    """

    id_l, min_l, max_l, med_l, mean_l = [], [], [], [], []

    for _, gsd in enumerate(gsds):
        dfi = pd.read_csv(gsd)
        id_l.append(Path(gsd).stem)
        min_l.append(np.min(dfi['ell: b-axis (px)']))
        max_l.append(np.max(dfi['ell: b-axis (px)']))
        med_l.append(np.median(dfi['ell: b-axis (px)']))
        mean_l.append(np.mean(dfi['ell: b-axis (px)']))

    res_df = pd.DataFrame(list(zip(id_l, min_l, max_l, med_l, mean_l)),
                          columns=['file_id', 'min', 'max', 'med', 'mean'])

    if save_results == True:
        if tar_dir:
            os.makedirs(Path(tar_dir), exist_ok=True)
        res_df.to_csv(f'{Path(tar_dir)}/dataset_object_size.csv',
                      sep=',',
                      index=False)

    return res_df


def map_grain_res_to_img(imgs,
                         pred_grains,
                         pred_res_props,
                         pred_ids,
                         m_string=None,
                         p_string=None):
    new_preds, new_res, new_id = [], [], []
    """
    Re-orders path lists to of prediction masks to a corresponding image path list.
    This function is needed to correctly match the structure split sets.
    Parameters
    ----------
    imgs : list
        Image paths defining the desired order.
    pred_grains, pred_res_props, pred_ids : iterable
        Corresponding grain results, properties, and identifiers.
    m_string, p_string : str or None
        Optional split markers for image stems and prediction IDs.

    Returns
    -------
    tuple of lists
        Matched grain results, properties, and IDs.
    """
    for kk in range(len(imgs)):
        if m_string:
            file_id = Path(imgs[kk]).stem.split(m_string)[0]
        else:
            file_id = Path(imgs[kk]).stem

        for pred, res, idi in zip(pred_grains, pred_res_props, pred_ids):
            if p_string:
                file_id2 = idi.split(p_string)[0]
            else:
                file_id2 = idi
            if file_id == file_id2:
                new_preds.append(pred)
                new_res.append(res)
                new_id.append(idi)

    return new_preds, new_res, new_id


def do_gsd(gsd):
    """
    Calculates the GSD for grains in one image.
    Parameters
    ----------
    gsd : array-like
        Grain-size values.

    Returns
    -------
    list or numpy.ndarray
        Percentile values, or 100 zeros when no input value is truthy.
    """
    if not any(gsd):
        return np.zeros(100)
    else:
        perc_dist = [np.percentile(gsd, p, axis=0) for p in range(100)]

    return perc_dist


def gsd_for_set(gsds, column='ell: b-axis (mm)'):
    """
    Calculates the GSD for a set of grains from several images.
    
    Parameters
    ----------
    gsds : list
        CSV file paths.
    column : str
        Grain-size column; defaults to ``'ell: b-axis (mm)'``.

    Returns
    -------
    tuple of lists
        Percentile distributions and corresponding filename stems.
    """

    gsd_l, id_l = [], []

    for grains in gsds:
        file_id = Path(grains).stem
        raw = pd.read_csv(grains, sep=',')[column]
        gsd = do_gsd(raw)
        gsd_l.append(gsd)
        id_l.append(file_id)

    return gsd_l, id_l


# Statistics
def get_key_percs(gsd, perc=[16, 50, 84, 96]):
    """
    Select and round percentile values from a distribution.
    
    Parameters
    ----------
    gsd : sequence
        Percentile distribution indexed by percentile number.
    perc : list of int
        Indices to select; defaults to 16, 50, 84, and 96.
    
    Returns
    -------
    numpy.ndarray
        Selected values rounded to one decimal place.
    """
    return np.round([gsd[perc[i]] for i in range(len(perc))], decimals=1)


def gsd_test_statistics(gsd1, gsd2, method='ks2amp'):
    """
    Calculate a two-sample KS or paired Wilcoxon statistic.
    
    Parameters
    ----------
    gsd1, gsd2 : array-like
        Distributions to compare.
    method : str
        Use ``'ks2samp'`` or ``'wilcoxon'``.
    
    Returns
    -------
    tuple or None
        Statistic and p-value for a recognized method; otherwise None.
    
    Notes
    -----
    The default method string is ``'ks2amp'``, which is not recognized.
    The current Wilcoxon branch returns ``(0, 0)`` if any paired
    difference is zero.
    """
    if method == 'ks2samp':
        a = stats.ks_2samp(gsd1, gsd2)
        return a.statistic, a.pvalue

    elif method == 'wilcoxon':
        if all(np.array(gsd1) - np.array(gsd2)) == 0:
            return 0, 0
        else:
            a = stats.wilcoxon(gsd1, gsd2)
        return a.statistic, a.pvalue


def get_avg_perc_delta(gsd1, gsd2, metric='mean'):
    """
    Summarize elementwise percentile differences.
    
    Parameters
    ----------
    gsd1, gsd2 : array-like
        Distributions to subtract as ``gsd1 - gsd2``.
    metric : str
        ``'mean'`` or ``'median'``; defaults to ``'mean'``.
    
    Returns
    -------
    float or None
        Mean or median difference, or None for an unrecognized metric.
    """
    if metric == 'mean':
        return np.mean(np.mean((np.array(gsd1) - np.array(gsd2))))
    elif metric == 'median':
        return np.mean(np.median((np.array(gsd1) - np.array(gsd2))))


def get_avg_perc_std(gsd1, gsd2, metric='mean'):
    """
    Calculate the standard deviation of percentile differences.
    
    Parameters
    ----------
    gsd1, gsd2 : array-like
        Distributions to subtract as ``gsd1 - gsd2``.
    metric : str
        ``'mean'`` or ``'median'``; defaults to ``'mean'``.
    
    Returns
    -------
    float or None
        Standard deviation of all differences, or None for an
        unrecognized metric.
    """
    if metric == 'mean':
        return np.mean(np.std((np.array(gsd1) - np.array(gsd2))))
    elif metric == 'median':
        return np.median(np.std((np.array(gsd1) - np.array(gsd2))))


def compare_gsds_to_gts(gsds,
                        lbls,
                        units='px',
                        CI=0.05,
                        mute=False,
                        return_std=False,
                        metric='mean'):
    """
    Compare paired grain-size distributions with ground-truth distributions.
    
    Parameters
    ----------
    gsds, lbls : list
        Prediction and ground-truth distributions.
    units : str
        Unit label used in printed output.
    CI : float
        P-value threshold; defaults to 0.05.
    mute : bool
        Suppress summary output.
    return_std : bool
        Also return standard deviations of paired differences.
    metric : str
        Difference summary passed to ``get_avg_perc_delta``.
    
    Returns
    -------
    tuple or None
        Difference summaries and KS p-values, optionally followed by
        standard deviations. Returns None if list lengths differ.
    """
    counter = 0
    dds, ps, stds = [], [], []

    if len(gsds) != len(lbls):
        print('Number of gsds and lbls do not match')
        return

    for lbl, gsd in zip(lbls, gsds):
        dd = get_avg_perc_delta(lbl, gsd, metric=metric)
        dds.append(dd)
        a, p = gsd_test_statistics(lbl, gsd, method='ks2samp')
        ps.append(p)
        if return_std == True:
            std = get_avg_perc_std(lbl, gsd, metric='mean')
            stds.append(std)
        counter += 1 if p < CI else 0

    if mute == False:
        print(
            'For ' + str(
                np.round(
                    ((len(lbls) - counter) / (len(lbls)) * 100), decimals=1)) +
            '% (' + str(len(lbls) - counter) + '/' + str(len(lbls)) +
            ') of tiles grains the size distribution is the same (within a confidence interval of '
            + str(1 - CI) + ').')
        print('The average percentile difference is',
              np.round(np.mean(dds), decimals=1), '(+/-',
              str(np.round(np.std(dds), decimals=1)) + ')',
              str(units) + '.')

    if return_std == True:
        return dds, ps, stds
    else:
        return dds, ps


def get_key_CIs(gsd_res, perc=[16, 50, 84, 96]):
    """
    Select confidence bounds for specified percentile indices.
    
    Parameters
    ----------
    gsd_res : sequence
        Median, upper-bound, and lower-bound percentile sequences.
    perc : list of int
        Percentile indices; defaults to 16, 50, 84, and 96.
    
    Returns
    -------
    numpy.ndarray
        Rounded ``[lower, upper]`` pairs. If the median sequence contains
        no truthy values, returns a one-dimensional array of zeros.
    """
    if not any(gsd_res[0]):
        ci_dists = np.zeros(len(perc))
    else:
        ci_dists = np.round([[gsd_res[2][perc[i]], gsd_res[1][perc[i]]]
                             for i in range(len(perc))],
                            decimals=1)

    return ci_dists


def count_ks_hits(df, CI=0.05):
    """
    Count KS p-values at or above a threshold.
    
    Parameters
    ----------
    df : pandas.DataFrame
        Table containing a ``'ks_p'`` column.
    CI : float
        P-value threshold; defaults to 0.05.
    
    Returns
    -------
    tuple
        Count and percentage of rows whose p-value is not below ``CI``.
    """
    counter = 0

    for i in range(len(df)):
        counter += 1 if df['ks_p'][i] < CI else 0
    if counter < 1:
        return len(df), 100
    else:
        return len(df) - counter, np.round((1 - counter / len(df)) * 100,
                                           decimals=1)


def avg_delta(df):
    """
    Calculate the mean of a summary table's ``delta_avg`` column.
    
    Parameters
    ----------
    df : pandas.DataFrame
        Table containing ``'delta_avg'``.
    
    Returns
    -------
    float
        Mean rounded to two decimal places.
    """
    return np.round(np.mean(df['delta_avg']), decimals=2)


def avg_std(df):
    """
    Calculate the mean of a summary table's ``delta_std`` column.
    
    Parameters
    ----------
    df : pandas.DataFrame
        Table containing ``'delta_std'``.
    
    Returns
    -------
    float
        Mean rounded to two decimal places.
    """
    return np.round(np.mean(df['delta_std']), decimals=2)


def summary_statistics(files,
                       id_list,
                       res_list=None,
                       res_dict=None,
                       key_perc=[16, 50, 84, 96],
                       sep=',',
                       unit='mm',
                       axis='b-axis',
                       approximation='ellipse',
                       method='bootstrapping',
                       save_summary=True,
                       data_id='pred',
                       mute=True,
                       column_name='ell: b-axis (px)'):
    """
    Create a per-file grain-size and uncertainty summary.

    Parameters
    ----------
    files : str or list
        Grain-size CSV path or list of paths.
    id_list : list
        Identifier for each file.
    res_list : list or None
        Uncertainty results corresponding to file order.
    res_dict : dict or None
        Uncertainty results keyed by identifier; takes precedence over
        ``res_list``.
    key_perc : list of int
        Percentile indices to summarize.
    sep : str
        Input field separator.
    unit, axis, approximation, method : str
        Metadata written to the summary.
    save_summary : bool
        Write a summary CSV.
    data_id : str
        Identifier included in the output filename.
    mute : bool
        Suppress the missing-results message.
    column_name : str
        Grain-size column to read.

    Returns
    -------
    pandas.DataFrame or None
        Summary table, or None if no uncertainty results are supplied.
    """
    if type(files) == str:
        files = [files]
    summary_df = pd.DataFrame()

    for i, file in enumerate(files):
        grains = data_loader.read_grains(file,
                                         sep=sep,
                                         column_name=column_name)
        file_id = id_list[i]
        n = len(grains)
        gsd = do_gsd(grains)
        key_p = get_key_percs(gsd, perc=key_perc)

        if res_dict is not None:
            key_CI = get_key_CIs(res_dict[file_id], perc=key_perc)
        elif res_list is not None:
            key_CI = get_key_CIs(res_list[i], perc=key_perc)
        else:
            if mute == False:
                print('No results provided.')
            return
        summary_dict = {
            f'D{key_perc[i]}': key_p[i]
            for i in range(len(key_perc))
        }
        summary_dict.update({
            f'CI D{key_perc[i]} (95%)': str(key_CI[i])
            for i in range(len(key_perc))
        })

        summary_df = pd.concat([
            summary_df,
            pd.DataFrame(
                {
                    'Image/Masks': file_id,
                    'number of grains': n,
                    **summary_dict,
                    'unit': unit,
                    'axis': axis,
                    'method': method,
                    'grain approximation': approximation,
                },
                index=[i])
        ],
                               axis=0)
    summary_df = summary_df.round(decimals=2)

    if save_summary:
        if any(x in str(Path(files[0]).as_posix()) for x in ['train', 'test']):
            summary_filepath = Path(
                f'{Path(files[0]).parents[2]}/{data_id}_summary_{method}_{approximation}.csv'
            )
        else:
            summary_filepath = Path(
                f'{Path(files[0]).parents[0]}/{data_id}_summary_{method}_{approximation}.csv'
            )
        summary_df.to_csv(summary_filepath, sep=',', index=False)

    return summary_df


def filter_by_threshold_size(masks,
                             properties=[
                                 'equivalent_diameter_area',
                                 'feret_diameter_max', 'eccentricity',
                                 'solidity', 'label', 'area', 'area_convex',
                                 'perimeter_crofton', 'minor_axis_length',
                                 'major_axis_length', 'centroid',
                                 'local_centroid'
                             ],
                             filters=None,
                             mute=True,
                             threshold=150,
                             remove='small',
                             metric='equivalent_diameter_area'):
    """
    Remove labeled grains above or below a property threshold.
    
    Parameters
    ----------
    masks : numpy.ndarray
        Labeled mask image.
    properties : list of str
        Region properties, including ``metric`` and ``'label'``.
    filters : dict or None
        Optional grain filters applied before thresholding.
    mute : bool
        Suppress selected messages.
    threshold : float
        Property threshold; defaults to 150.
    remove : str
        ``'small'`` removes values below the threshold; ``'large'``
        removes values above it.
    metric : str
        Property used for thresholding; defaults to
        ``'equivalent_diameter_area'``.
    
    Returns
    -------
    tuple
        Filtered mask and property DataFrame calculated before threshold
        removal. Both are None for an empty input mask.
    
    Notes
    -----
    Optional preliminary filtering can modify the input mask in place.
    """

    _, num = label(masks, return_num=True)
    mask_new = None
    props_df = None

    if num > 0:
        if filters:
            _, masks = filter_grains(labels=masks,
                                     properties=properties,
                                     filters=filters,
                                     mask=masks,
                                     mute=mute)
        mask_new = masks.copy()
        props_df = pd.DataFrame(regionprops_table(masks,
                                                  properties=properties))

        if remove == 'small':
            filtered = props_df[props_df[metric] < threshold]
        elif remove == 'large':
            filtered = props_df[props_df[metric] > threshold]

        bad_grains = [
            x for x in props_df['label'].values
            if x in filtered['label'].values
        ]

        if mute == False:
            print(
                f'{len(props_df)-len(bad_grains)} kept: {len(bad_grains)} {remove} grains of {len(props_df)} removed.'
            )

        for i in bad_grains:
            mask_new[masks == i] = 0
    else:
        if mute == False:
            print('empty preds!')

    return mask_new, props_df
