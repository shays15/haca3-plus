import os
from glob import glob
import torch
from torch.utils.data.dataset import Dataset
import numpy as np
from torchvision.transforms import Compose, Pad, CenterCrop, ToPILImage #,ToTensor
import torchio as tio
import nibabel as nib

# default_transform = Compose([ToPILImage(), Pad(40), CenterCrop([224, 224])])
default_transform = Compose([Pad(40), CenterCrop([224, 224])])

transform_dict = {
    tio.RandomMotion(degrees=(15, 30), translation=(10, 20)): 0.25,
    tio.RandomNoise(std=(0.01, 0.1)): 0.25,
    tio.RandomGhosting(num_ghosts=(4, 10)): 0.25,
    tio.RandomBiasField(): 0.25
}
degradation_transform = tio.OneOf(transform_dict)
contrast_names = ['T1PRE', 'T2', 'PD', 'FLAIR']
# contrast_names = ['T1PRE', 'T2', 'PD', 'FLAIR','T1POST']


def get_tensor_from_fpath(fpath, normalization_method):
    if os.path.exists(fpath):
        image = np.squeeze(nib.load(fpath).get_fdata().astype(np.float32)).transpose([1, 0])
        if normalization_method == 'wm':
            image = image / 2.0
        elif normalization_method == '01':
            p95 = np.percentile(image, 95)  # np.percentile flattens by default
            image = image / (p95 + 1e-5)
            image = np.clip(image, 0.0, 5.0)
        else: 
            image = image
            
        #image = np.array(default_transform(image))
        #image = ToTensor()(image)
        image = torch.from_numpy(image).unsqueeze(0)  # [1,H,W]
        image = default_transform(image)
        
    else:
        image = torch.ones([1, 224, 224])
    return image


def background_removal(image_dicts):
    num_contrasts = len(contrast_names)
    mask = torch.ones((1, 224, 224))
    for image_dict in image_dicts:
        mask = mask * image_dict['image'].ge(1e-8)
    for i in range(num_contrasts):
        image_dicts[i]['image'] = image_dicts[i]['image'] * mask
        image_dicts[i]['image_degrade'] = image_dicts[i]['image_degrade'] * mask
        image_dicts[i]['mask'] = mask.bool()
    return image_dicts


class HACA3Dataset(Dataset):
    def __init__(self, dataset_dirs, contrasts, orientations, mode='train', normalization_method='01'):
        self.mode = mode
        self.dataset_dirs = dataset_dirs
        self.contrasts = contrasts
        self.orientations = orientations
        self.t1_paths, self.site_ids = self._get_file_paths()
        self.normalization_method = normalization_method

    def _get_file_paths(self):
        fpaths, site_ids = [], []
        for site_id, dataset_dir in enumerate(self.dataset_dirs):
            for orientation in self.orientations:
                t1_paths = sorted(glob(os.path.join(dataset_dir, self.mode, f'*T1PRE*{orientation.upper()}*nii.gz')))
                fpaths += t1_paths
                site_ids += [site_id] * len(t1_paths)
        return fpaths, site_ids

    def __len__(self):
        return len(self.t1_paths)

    def __getitem__(self, idx: int):
        image_dicts = []
        for contrast_id, contrast_name in enumerate(contrast_names):
            image_path = self.t1_paths[idx].replace('T1PRE', contrast_name)
            image = get_tensor_from_fpath(image_path, self.normalization_method)
            image_degrade = degradation_transform(image.unsqueeze(1)).squeeze(1)
            site_id = self.site_ids[idx]
            image_dict = {'image': image,
                          'image_degrade': image_degrade,
                          'site_id': site_id,
                          'contrast_id': contrast_id,
                          'exists': 0 if image[0, 0, 0] > 0.9999 else 1}
            image_dicts.append(image_dict)
        return background_removal(image_dicts)


class HACA3Dataset3d(Dataset):
    def __init__(
        self, dataset_dirs, contrasts=None, orientations=None,
        mode='train', normalization_method='01', patch_size=128,
        random_crop=False
    ):
        self.dataset_dirs = dataset_dirs
        self.contrasts = contrasts or contrast_names
        self.orientations = orientations or ['axial']
        self.mode = mode
        self.normalization_method = normalization_method
        self.patch_size = patch_size
        self.random_crop = random_crop and mode == 'train'
        self.samples = self._get_file_paths()
        print(f'HACA3Dataset3d ({mode}): {len(self.samples)} samples')

    def _get_file_paths(self):
        samples = []
        patterns = {
            'T1PRE': '*BRAIN-T1-*PRE*',
            'T2': '*BRAIN-T2-*',
            'PD': '*BRAIN-PD-*',
            'FLAIR': '*BRAIN-FLAIR-*'
        }
        for site_id, dataset_dir in enumerate(self.dataset_dirs):
            data_dir = os.path.join(dataset_dir, self.mode)
            t1_paths = sorted(glob(os.path.join(
                data_dir, '*BRAIN-T1-*PRE*.nii.gz'
            )))
            for t1_path in t1_paths:
                filename = os.path.basename(t1_path)
                session_id = '_'.join(filename.split('_')[:2])
                paths = {'T1PRE': t1_path}
                for contrast in self.contrasts:
                    if contrast == 'T1PRE':
                        continue
                    matches = sorted(glob(os.path.join(
                        data_dir, f'{session_id}*{patterns[contrast]}.nii.gz'
                    )))
                    paths[contrast] = matches[0] if matches else None
                samples.append({
                    'paths': paths,
                    'site_id': site_id,
                    'session_id': session_id
                })
        return samples

    def __len__(self):
        return len(self.samples)

    def _load_volume(self, path):
        nii = nib.load(path)
        image = nii.get_fdata(dtype=np.float32)
        if image.ndim != 3:
            raise ValueError(
                f'Expected 3D volume: {path}, got {image.shape}'
            )
        if self.normalization_method == 'wm':
            image = image / 2.0
        elif self.normalization_method == '01':
            p95 = np.percentile(image, 95)
            image = np.clip(image / (p95 + 1e-5), 0.0, 5.0)
        return torch.from_numpy(
            np.ascontiguousarray(image)
        ).unsqueeze(0)

    def _get_patch_coordinates(self, shape):
        coordinates = []
        for dim in shape:
            if dim < self.patch_size:
                raise ValueError(
                    f'Volume dimension {dim} is smaller '
                    f'than patch size {self.patch_size}'
                )
            if self.random_crop:
                start = np.random.randint(
                    0, dim - self.patch_size + 1
                )
            else:
                start = (dim - self.patch_size) // 2
            coordinates.append(int(start))
        return coordinates

    def _crop_volume(self, volume, coordinates):
        d, h, w = coordinates
        p = self.patch_size
        return volume[:, d:d+p, h:h+p, w:w+p]

    def _extract_slice(self, volume, axis, index):
        return volume.select(dim=axis + 1, index=index)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        paths = sample['paths']
        site_id = sample['site_id']
        reference = self._load_volume(paths['T1PRE'])
        coordinates = self._get_patch_coordinates(reference.shape[1:])

        # Assumes native NIfTI axes are sagittal, coronal, axial.
        orientation_to_axis = {
            'sagittal': 0, 'coronal': 1, 'axial': 2
        }
        if self.mode == 'train':
            orientation = np.random.choice(self.orientations)
        else:
            orientation = self.orientations[0]
        axis = orientation_to_axis[orientation.lower()]
        patch_slice_index = self.patch_size // 2
        full_slice_index = coordinates[axis] + patch_slice_index

        volumes = {}
        exists = {}
        for contrast in self.contrasts:
            path = paths.get(contrast)
            if path is None:
                volumes[contrast] = torch.zeros_like(reference)
                exists[contrast] = 0
            else:
                volume = self._load_volume(path)
                if volume.shape != reference.shape:
                    raise ValueError(f'Shape mismatch: {path}')
                volumes[contrast] = volume
                exists[contrast] = 1

        # Common foreground mask, excluding unavailable contrasts.
        mask_full = torch.ones_like(reference, dtype=torch.bool)
        for contrast in self.contrasts:
            if exists[contrast]:
                mask_full &= volumes[contrast] >= 1e-8

        mask_3d = self._crop_volume(mask_full, coordinates)
        mask_2d = self._extract_slice(mask_3d, axis, patch_slice_index)

        image_dicts = []
        for contrast_id, contrast in enumerate(self.contrasts):
            volume = volumes[contrast] * mask_full
            image_3d = self._crop_volume(volume, coordinates)
            image_2d = self._extract_slice(
                image_3d, axis, patch_slice_index
            )
            image_full_slice = self._extract_slice(
                volume, axis, full_slice_index
            )
            image_full_slice = default_transform(image_full_slice)

            # Augmentation is disabled for the initial overfit experiment.
            image_dicts.append({
                'image': image_2d,
                'image_degrade': image_2d.clone(),
                'image_3d': image_3d,
                'image_degrade_3d': image_3d.clone(),
                'image_full_slice': image_full_slice,
                'mask': mask_2d,
                'mask_3d': mask_3d,
                'site_id': site_id,
                'contrast_id': contrast_id,
                'exists': exists[contrast],
                'slice_axis': axis,
                'slice_index': patch_slice_index,
                'full_slice_index': full_slice_index,
                'patch_coordinates': torch.tensor(coordinates)
            })
        return image_dicts
