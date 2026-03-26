import h5py
import os


def get_hdf5_fn(dataset_filename):
    def get_hdf5_data():
        if os.path.isdir(dataset_filename):
            all_h5_files = sorted(
                os.path.join(dataset_filename, f)
                for f in os.listdir(dataset_filename)
                if f.endswith(".h5")
            )
            return [h5py.File(f, "r") for f in all_h5_files]
        else:
            return h5py.File(dataset_filename, "r")

    return get_hdf5_data
