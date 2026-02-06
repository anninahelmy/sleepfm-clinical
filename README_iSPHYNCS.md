# ReadMe 

This is the ReadMe for the strucutre of the SleepFM projected adapted to our own iSPHYNCS dataset. 

## 🧱 Preparation of the Dataset


**prepare_annotation.py**
This script prepares sleep annotation and diagnosis metadata for downstream training and evaluation.

The script performs the following steps:
1.	**Annotation conversion** (30s → 5s): Sleep stage annotations provided in 30-second epochs are converted into 5-second epochs to match the temporal resolution expected by the SleepFM downstream models.

2.	**Diagnosis label extraction**: Subject-level diagnosis labels are extracted from an overview table and saved as CSV files:
	-	labels_diag.csv – primary diagnosis
	-	labels_icsd3.csv – ICSD-3 diagnosis labels

3.	**Stratified dataset split**: Subjects are split into train / validation / test sets using stratified sampling based on diagnosis labels to preserve class distributions across splits.

4.	**Split export**: The resulting subject splits are saved as a JSON file (dataset_split.json) for use in embedding generation and downstream finetuning pipelines.

__Dataset is found here:__ 

$\verb|path_to_dataset = sleepfm-clinical/data/dataset_sleepfm_sphyncs|$
In there we have the following files: 
- "sphyncs_id-raw.hdf5": cropped raw datafiles 
- "sphyncs_id-raw.csv": which are the sleep staging annotations per  patient 
- "labels_diag.csv": the labels of the diagnosis per patient 
- "labels_icsd3": the labels of the ICSD3 diagnosis per patient 

the overview file can be found under:     
$\verb|"/media/annina/Extreme_SSD2/SPHYNCS/Processed/files/MEDIA_current/2026-01-28/2026-01-28_MEDIA_filtered_edf.csv"|$


## 💤 Sleep Staging 
Sleep Staging is performed in two stages: 
1. Embedding generation (foundation model)
2. Head finetuning (sleep staging classifier)

Because whole-night recordings are long (8-10 hours), we do not process the entire night at once. 
Instead, we split the night into overlapping temporal windows. 

### 🤖 1. Embedding Generation (Foundation Model)
- Raw PSG signals are split into fixed-duration chunks (e.g. 5 minutes of signal)
- Each chunk is converted into a sequence of embeddings
- Each embedding corresponds to 5 seconds of signal (which is th epatch size; how much raw signal is compressed into one embedding vector (640 = 5s*128Hz))

After embedding generation, each subject has an HDF5 file:

$\verb|subject_id.hdf5|$: 

  ├── BAS   → (T, 128)

  ├── RESP  → (T, 128)

  ├── EKG   → (T, 128)

  └── EMG   → (T, 128)

With $T$ = number of 5-second tokens in the night
$128$ = embedding dimension. 

At this point, the foundation model is frozen.🧊

### 2. 🐻 Finetuning the Sleep Staging Head 
The sleep staging model ($\verb|SleepEventsLSTMClassifier|$) operates only on **embeddings**.

Input Shape: (B, C, S, E)
With 
- $B$ = batch size
- $C$ = number of modalities (e.g. 4)
- $S$ = sequence length (context window)
- $E$ = embedding dimension (128)

Rather than processing the full night at once, we slide a fixed-size window over time. 
[ 1 … 1024 ]

        [ 512 … 1536 ]

              [ 1024 … 2048 ]
                     ...
**Important**: Context vs. max_seq_length 
- context: used in the dataset (how many embedding timesteps we load per training samples e.g. 5 minutes, then context needs to be 60 as one timestep is 5 seconds)
```yaml
context: 1024
```
$\rightarrow$ number of tokens loaded per sample; defines how long each window is, controls how much of the night the model sees at once!

```
1024 tokens × 5 seconds = ~85 minutes
```

- max_seq_length: used in the model 
```yaml
model_params: 
	max_seq_length: 1024
```
$\rightarrow$ upper bound for positional encoding. Safety limit inside the Transfomer. Must be $\geq$ context. If max_seq_length < context, sequences will be truncated. 

**Recommended: max_seq_length == context** 
Sleep Staging does not summarize the whole night. It only prcoesses windows up to max_seq_length, not the whole recording. 
The full night is only every summarized in the diagnosis models, not in sleep staging. 

