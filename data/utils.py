from pathlib import Path
from collections import ChainMap
import blosc2
from monai.data.meta_tensor import MetaTensor
from monai.config import KeysCollection
from monai.transforms import MapTransform


class Blosc2Reader4nnUNetv2Preprocessing(MapTransform):
    def __init__(
            self,
            keys: KeysCollection,
            label_key: str = None,
            save_filename_or_obj: bool = False,
            allow_missing_keys: bool = False,
    ):
        super().__init__(keys, allow_missing_keys)
        self.label_key = label_key
        self.save_filename_or_obj = save_filename_or_obj

    def __call__(self, data):
        d = dict(data)
        if self.save_filename_or_obj:
            if 'filename_or_obj' not in d:
                d['filename_or_obj'] = {}

        for key in self.key_iterator(d):
            if not isinstance(d[key], (str, Path)):
                continue

            if self.save_filename_or_obj:
                d['filename_or_obj'][key] = d[key]
            b2_obj = None
            try:
                b2_obj = blosc2.open(str(d[key]), mode='r')
                img_array = b2_obj[:].copy()
            finally:
                if b2_obj is not None:
                    del b2_obj
            if self.label_key is not None and key == self.label_key:
                img_array[img_array < 0] = 0
            img_array = MetaTensor(img_array)

            d[key] = img_array

        return d


class DeBugShape(MapTransform):
    def __init__(
            self,
            keys: KeysCollection,
            allow_missing_keys=False
    ):
        super().__init__(keys, allow_missing_keys)

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            print(d[key].shape)
        return d


class WriteFilenameOrObj(MapTransform):
    def __init__(self, keys, allow_missing_keys=False):
        super().__init__(keys, allow_missing_keys)

    def __call__(self, data):
        d = dict(data)
        if d.get('filename_or_obj') is None:
            return d
        for key in self.key_iterator(d):
            if isinstance(d[key], MetaTensor):
                d[key].meta['filename_or_obj'] = str(d['filename_or_obj'][key])
        d.pop('filename_or_obj', None)
        return d


def get_data_path_dicts(
        data_info: list[dict[str, any]]
) -> list[dict[str, any]]:
    if data_info is None or len(data_info) == 0:
        raise ValueError('data_info is empty')
    data = []
    for idx in range(len(data_info)):
        data.append(
            get_single_data_path_dicts(data_info[idx]['key'], Path(data_info[idx]['path']), data_info[idx]['format']))
    lengths = [len(sub_list) for sub_list in data]
    if len(set(lengths)) > 1:
        raise ValueError("number of paths do not match")
    result = []
    for dict_group in zip(*data):
        new_merged_dict = dict(ChainMap(*dict_group))
        result.append(new_merged_dict)
    return result


def get_single_data_path_dicts(
        key,
        path: Path,
        data_format
):
    paths = sorted(path.rglob(f'*.{data_format}'))
    if not paths:
        raise ValueError(f"Warning: No files found for key '{key}' at path '{path}' with format '{data_format}'")
    return [{key: path} for path in paths]
