Let  me break this down simply for you. maybe we'll start a new plan after this.

The CV orchestator should determine the cached model io npz it needs, sees if it has them cached. for ones it doesn't have cached, loads from disk the CSVs and applies `__call__(accel_i, normalize=False, padding=False, features=True)` for each `accel_i` it got from `set_object.get_feature_data("accelerometer", id_i).to_numpy()` this gives us some raw inputs we can save and use to determine later normalization. we don't wantt o padd this yet, because we want to preserve the statistics for normalizaiton.

when we call the processing config object function with signature `__call__(accel_array, data_set_name: str | None = None, normalize: bool = True, padding: bool = False)` which applies the following logic:
1. if normalize = False, just apply the preprocessing. do NOT attempt to normalize, in any way, whatsoever, for any reason.
2. if normalize = True but `data_set_name = None` then normalize this recording as though it's a full dataset on it's own. the normalization method is applied, but cached constants are not used.
3. if normalize = True and `data_set_name` is not None, then it sees if it has stats for that set. if not, this throws an error saying we need to fit. if we do have it, we use the stats for that to normalize the recording at the end.  
4. if padding = True, apply the padding the ProcesingConfig has unless target_x_length is not set in which case it does not pad. if padding = False, do not pad.


-- steps 2 and 3 are done by `.normalize(array: (T, F), data_set_name: str | None) -> np.ndarray` a new function. return shape is `(T, F)`

In any case, __call__ will return (T, F) shaped arrays. we have this List[ndarray] that have different shape[0] values.

I think it might be time to tackle a long-standing TODO: create a DataSetConfig that organizes data like:
1. "g" normalization constant for the raw accelerometer
2. recording if it `has_N4` or not
3. preferred color to use when plotting data just from this set. so that for example `HEALTHY_COLOR =  "#E69F00"` from @pisces2/src/pisces2/plotting.py can be stored on the DataSetConfig for the "Healthy" / "walch_et_al" dataset. 
4. "pretty_name" that servers a similar role, based on the names for what we do with `pretty_set_names` dictionary right now.

these objects should be serializable to JSON, such taht I can save them inside the data set directories as `set_config.json` and when `DataSetObject` is instantiated, it loads this config. what I'm not sure about is how to pass this info into the plotting and cross validation functions. it seems like {"walch_et_al": <DataSetConfig for walch, aka the one with .pretty_name = "Healthy">, "hf_cleaned": <DataSetConfig for cleaned clinical>, ...} could work but i'll leave that up to you. things like the scorer and live plotter need names and colors to embed into their results artifacts, which my primary goal is to centralize with these `DataSetConfig` objects.

once we have those configs, we can more easily and reproducibly do the PSG normalization steps.

now we can make a ModelIOBundle with *unnormalized, unpadded* `.X` and the corresponding `y` that has been adjusted based on if the raw PSG has N4 or not. But this y has not been assigned to the number of stages defined by the experiment config taht's driving cv_orchestrator.


okay, so now we have either loaded all teh NPZ model IO bundles from disk, or computed them. finally, we can combine these into one big ModelIoBundle. 

this happens by calling .fit_transform on the proc_cfg. that takes a List[Tuple[np.ndarray, data_set_name]] where the np.ndarray are shaped like (T, F) still, determines the norm based on data sets, records those stats, applies the `.normalize` fuction. We get back probably one big array like `(B, target_x_length, F)` taht we can use directly for `combined_io.X`. 

then we can pad the N4-normlaized `y` and make `combined_io = ModelIOBundle(X, y, data_set_names, subject_ids)`

To finish setting up `y` I want you to make a new instance method on `ModelIOBundle` called `.y_for_n_classes(num_classes: int)` taht works liek `_prepare_y`:
```python
    def _prepare_y(self, psg: np.ndarray, num_classes: int) -> np.ndarray:
        # create a numpy function to map psg values
        psg_mapping = {}
        if num_classes == 2:
            psg_mapping = PSG_MAPPING_WS
        elif num_classes == 3:
            psg_mapping = PSG_MAPPING_WNR
        elif num_classes == 4:
            psg_mapping = PSG_MAPPING_WLDR
        psg_map = np.vectorize(lambda x: psg_mapping.get(x, x))
        return psg_map(psg)
```
so that we can then do 

`combined_io.y = combined_io.y_for_n_classes(num_classes)`

Just to clarify a few points:
- I really really want to use ProcessingConfig meaninfully in the pipeline
- we need to deprecate some code to make it more modular.
- ProcessingConfig objects focus on input features and do NOT worry about output features. They can transform naively, or with trained normalization, or treating the recording as its own data set.