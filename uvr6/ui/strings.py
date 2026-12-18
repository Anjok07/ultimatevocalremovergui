"""UI strings from UVR5 gui_data/constants.py: help hints, labels, dialogs.

Generated from the UVR5 constants, then kept by hand. Help texts are the
tooltips the window shows when Help Hints are enabled.
"""
from __future__ import annotations

# fmt: off
LEAD_VOCAL_STEM_LABEL = 'Lead Vocals'
BV_VOCAL_STEM_LABEL = 'Backing Vocals'
TIME_TEXT = '_time_stretched'
PITCH_TEXT = '_pitch_shifted'
VR_PLACEMENT_TEXT = 'Place models in "models/VR_Models" directory.'
MDX_PLACEMENT_TEXT = 'Place models in "models/MDX_Net_Models" directory.'
DEMUCS_PLACEMENT_TEXT = 'Place models in "models/Demucs_Models" directory.'
DEMUCS_V3_V4_PLACEMENT_TEXT = 'Place items in "models/Demucs_Models/v3_v4_repo" directory.'
INVALID_INPUT = ('Invalid Input', 'UVR cannot use the selected input.\n\nPlease make sure the file still exists and is an audio file, then try again.')
INVALID_EXPORT = ('Invalid Output Folder', 'The selected output folder cannot be used.\n\nPlease make sure the folder still exists, then try again.')
INVALID_ENSEMBLE = ('Not Enough Models', 'An ensemble needs at least two models. Please select two or more, then try again.')
INVALID_MODEL = ('No Model Chosen', 'Please choose a model to continue.')
ERROR_OCCURED = ('Error Occurred', '\n\nWould you like to open the Error Log to see the full details?\n')
COMPENSATE_HELP = 'Compensates the audio of the primary stems to allow for a better secondary stem.'
MDX_N_FFT_SCALE_SET_HELP = 'Specify the N_FFT size used during model training.'
VR_MODEL_PARAM_HELP = 'Select the required parameters to run the chosen model.'
INPUT_FOLDER_BUTTON_HELP = 'Open Input Folder Button:\nOpen the directory containing the selected input audio file(s).'
OUTPUT_FOLDER_BUTTON_HELP = 'Open Output Folder Button:\nOpen the selected output folder.'
CHOOSE_MODEL_HELP = 'Each processing method has its own set of options and models.\nChoose the model associated with the selected processing method here.'
SECONDARY_MODEL_HELP = 'Choose the Secondary Model:\nSelect the secondary model associated with the stem you want to process with the current method.'
STORAGE_ERROR = ('Insufficient Storage', 'There is not enough free space on the drive UVR is saving to. UVR needs at least 3 GB free to continue.\n\nPlease free up some space, or choose an output folder on another drive, then try again.\n\n')
STORAGE_WARNING = ('Available Storage Low', 'The drive UVR is saving to is running low on free space. UVR needs at least 3 GB free to work properly.\n\n')
CONFIRM_WARNING = '\nAre you sure you want to continue?'
EXIT_PROCESS_ERROR = ('Processing in Progress', 'UVR is still processing. Please wait for it to finish, or stop it, before you close UVR.')
EXIT_HALTED_PROCESS_ERROR = ('Stopping Process', 'UVR is still stopping the current process. Please wait for it to finish before you close UVR.')
EXIT_DOWNLOAD_ERROR = ('Download in Progress', 'A download is still running. Please stop it, or wait for it to finish, before you close UVR.')
SET_TO_DEFAULT_PROCESS_ERROR = ('Processing in Progress', 'Settings cannot be reset while UVR is processing. Please wait for the process to finish, or stop it, then try again.')
INSTALL_MODELS_PROCESS_ERROR = ('Processing in Progress', 'Models cannot be installed while UVR is processing. Please wait for the process to finish, or stop it, then try again.')
SET_TO_ANY_PROCESS_ERROR = ('Processing in Progress', 'Settings cannot be saved, loaded or reset while UVR is processing. Please wait for the process to finish, or stop it, then try again.')
RESET_ALL_TO_DEFAULT_WARNING = ('Reset Settings Confirmation', 'Every setting will go back to its default.\n\nAre you sure you want to continue?')
INVALID_ONNX_MODEL_ERROR = ('Invalid Model', 'The selected file is not a valid MDX-Net model. The Error Log has the details.')
INVALID_PARAM_MODEL_ERROR = ('Select Model Param', "Please choose a model param or click 'Cancel'.")
STOP_PROCESS_CONFIRM = ('Stop Processing', 'This will stop the current process before it finishes.\n\nAre you sure you want to stop?')
DELETE_ENS_ENTRY = ('Confirm Removal', 'Are you sure you want to remove this entry?')
CHOOSE_PROC_METHOD_MAIN_LABEL = 'CHOOSE PROCESS METHOD'
SELECT_SAVED_SETTINGS_MAIN_LABEL = 'SELECT SAVED SETTINGS'
CHOOSE_MDX_MODEL_MAIN_LABEL = 'CHOOSE MDX-NET MODEL'
CHOOSE_MODEL_MAIN_LABEL = 'CHOOSE MODEL'
OUTPUT_STEMS_MAIN_LABEL = 'OUTPUT STEMS'
MODEL_FAMILY_MAIN_LABEL = 'MODEL FAMILY'
BATCHES_MDX_MAIN_LABEL = 'BATCH SIZE'
VOL_COMP_MDX_MAIN_LABEL = 'VOLUME COMPENSATION'
SEGMENT_MDX_MAIN_LABEL = 'SEGMENT SIZE'
SELECT_VR_MODEL_MAIN_LABEL = 'CHOOSE VR MODEL'
AGGRESSION_SETTING_MAIN_LABEL = 'AGGRESSION SETTING'
WINDOW_SIZE_MAIN_LABEL = 'WINDOW SIZE'
CHOOSE_APOLLO_MODEL_MAIN_LABEL = 'CHOOSE APOLLO MODEL'
CHOOSE_MEDLEYVOX_MODEL_MAIN_LABEL = 'CHOOSE MEDLEYVOX MODEL'
MEDLEYVOX_MODE_MAIN_LABEL = 'PROCESSING'
CHOOSE_UNIVERSR_MODEL_MAIN_LABEL = 'CHOOSE UNIVERSR MODEL'
CHOOSE_DENOISER_MODEL_MAIN_LABEL = 'CHOOSE DENOISER MODEL'
UNIVERSR_BANDWIDTH_MAIN_LABEL = 'INPUT BANDWIDTH'
UNIVERSR_STEPS_MAIN_LABEL = 'ODE STEPS'
UNIVERSR_METHOD_MAIN_LABEL = 'ODE METHOD'
UNIVERSR_GUIDANCE_MAIN_LABEL = 'GUIDANCE SCALE'
UNIVERSR_SEED_MAIN_LABEL = 'SEED'
CHOOSE_AUDIOSR_MODEL_MAIN_LABEL = 'CHOOSE AUDIOSR MODEL'
CHOOSE_MIDI_MODEL_MAIN_LABEL = 'CHOOSE MIDI MODEL'
MIDI_INSTRUMENTS_MAIN_LABEL = 'INSTRUMENTS'
AUDIOSR_MODE_MAIN_LABEL = 'PROCESSING'
AUDIOSR_CUTOFF_MAIN_LABEL = 'CUTOFF'
AUDIOSR_CHANNELS_MAIN_LABEL = 'STEREO'
AUDIOSR_STEPS_MAIN_LABEL = 'DDIM STEPS'
AUDIOSR_GUIDANCE_MAIN_LABEL = 'GUIDANCE SCALE'
AUDIOSR_SEED_MAIN_LABEL = 'SEED'
CHOOSE_DEMUCS_MODEL_MAIN_LABEL = 'CHOOSE DEMUCS MODEL'
CHOOSE_STEMS_MAIN_LABEL = 'CHOOSE STEM(S)'
CHOOSE_SEGMENT_MAIN_LABEL = 'SEGMENT'
ENSEMBLE_OPTIONS_MAIN_LABEL = 'SAVED ENSEMBLES'   # UVR5's "ENSEMBLE OPTIONS": the Manual Ensemble tool's menu has that name
CHOOSE_MAIN_PAIR_MAIN_LABEL = 'MAIN STEM PAIR'
CHOOSE_ENSEMBLE_ALGORITHM_MAIN_LABEL = 'ENSEMBLE ALGORITHM'
AVAILABLE_MODELS_MAIN_LABEL = 'AVAILABLE MODELS'
CHOOSE_AUDIO_TOOLS_MAIN_LABEL = 'CHOOSE AUDIO TOOL'
CHOOSE_MANUAL_ALGORITHM_MAIN_LABEL = 'CHOOSE ALGORITHM'
CHOOSE_RATE_MAIN_LABEL = 'RATE'
CHOOSE_SEMITONES_MAIN_LABEL = 'SEMITONES'
GPU_CONVERSION_MAIN_LABEL = 'GPU Conversion'
FILE_ONE_MAIN_LABEL = 'PRIMARY AUDIO'
FILE_TWO_MAIN_LABEL = 'SECONDARY AUDIO'
TRACK_A_MAIN_LABEL = 'Track A'
TRACK_B_MAIN_LABEL = 'Track B'
FILE_ONE_MATCH_MAIN_LABEL = 'TARGET AUDIO'
FILE_TWO_MATCH_MAIN_LABEL = 'REFERENCE AUDIO'
TIME_WINDOW_MAIN_LABEL = 'TIME ADJUSTMENT'
INTRO_ANALYSIS_MAIN_LABEL = 'INTRO ANALYSIS'
VOLUME_ADJUSTMENT_MAIN_LABEL = 'VOLUME ADJUSTMENT'
APOLLO_OVERLAP_MAIN_LABEL = 'OVERLAP'
OVERLAP_MAIN_LABEL = 'OVERLAP'
APOLLO_CHUNK_MAIN_LABEL = 'CHUNK SIZE'
PHASE_OPT_MAIN_LABEL = 'Swap Option'
PHASE_LOW_MAIN_LABEL = 'LOW CUTOFF (HZ)'
PHASE_HIGH_MAIN_LABEL = 'HIGH CUTOFF (HZ)'
PHASE_SCALE_MAIN_LABEL = 'SCALE FACTOR'
CANCEL_TEXT = 'Cancel'
CONFIRM_TEXT = 'Confirm'
EDIT_CONFIG_TEXT = 'Edit Model Param'
INSTALL_CONFIG_TEXT = 'Install New Yaml'
OPEN_YAML_FOLDER_TEXT = 'Open Yaml Folder'
SELECT_MODEL_TEXT = 'Select Model'
SELECT_MODEL_I_TEXT = 'Select Model to Install'
MOVING_MODEL_TEXT = 'Importing Model...'
CHOOSE_MODEL_INSTALL_TEXT = 'Choose Model to Install'
SAVE_TEXT = 'Save'
OVERLAP_TEXT = 'Overlap'
ACCEPT_ANY_INPUT_TEXT = 'Accept Any Input'
ACTIVATE_PRE_PROCESS_MODEL_TEXT = 'Activate Pre-process Model'
ACTIVATE_SECONDARY_MODEL_TEXT = 'Activate Secondary Model'
ADDITIONAL_MENUS_INFORMATION_TEXT = 'Additional Menus & Information'
ADDITIONAL_SETTINGS_TEXT = 'Additional Settings'
ADVANCED_ALIGN_TOOL_OPTIONS_TEXT = 'Advanced Align Tool Options'
ADVANCED_DEMUCS_OPTIONS_TEXT = 'Advanced Demucs Options'
ADVANCED_ENSEMBLE_OPTIONS_TEXT = 'Advanced Ensemble Options'
ADVANCED_MDXNET23_OPTIONS_TEXT = 'Advanced Multi-Network Options'
ADVANCED_MDXNET_OPTIONS_TEXT = 'Advanced MDX-Net Options'
ADVANCED_OPTION_MENU_TEXT = 'Advanced Option Menu'
ADVANCED_VR_OPTIONS_TEXT = 'Advanced VR Options'
AGGRESSION_SETTING_TEXT = 'Aggression Setting'
APPEND_ENSEMBLE_NAME_TEXT = 'Append Ensemble Name'
APPLICATION_DOWNLOAD_CENTER_TEXT = 'Application Download Center'
APPLICATION_UPDATES_TEXT = 'Application Updates'
AUDIO_FORMAT_SETTINGS_TEXT = 'Audio Format Settings'
BALANCE_VALUE_TEXT = 'Balance Value'
BATCH_SIZE_TEXT = 'Batch Size'
BV_MODEL_TEXT = 'BV Model'
CHANGE_MODEL_DEFAULT_TEXT = 'Change Model Default'
CHANGE_MODEL_DEFAULTS_TEXT = 'Change Model Defaults'
CHANGE_PARAMETERS_TEXT = 'Change Parameters'
SET_MODEL_ALIAS_TEXT = 'Set Model Alias'
SET_MODEL_ALIAS_E_TEXT = 'This option allows users to choose a new alias for the chosen model.'
SET_MODEL_ALIAS_I_TEXT = 'This option allows users to choose an alias for the installed model.'
SELECT_MODEL_BULK_TEXT = 'Bulk Model Config'
CHOOSE_ADVANCED_MENU_TEXT = 'Choose Advanced Menu'
CHOOSE_MODEL_PARAM_TEXT = 'Choose Model Param'
EDIT_MODEL_PARAM_TEXT = 'Edit Model Param Stems'
CLEAR_AUTOSET_CACHE_TEXT = 'Clear Auto-Set Cache'
DEMUDDER_OPTIONS_TEXT = 'De-mudder Options'
COMBINE_STEMS_TEXT = 'Combine Stems'
CONFIRM_UPDATE_TEXT = 'Confirm Update'
COPIED_TEXT = 'Copied!'
COPY_ALL_TEXT_TEXT = 'Copy All Text'
DEFINED_PARAMETERS_DELETED_TEXT = 'Defined Parameters Deleted'
DELETE_PARAMETERS_TEXT = 'Reset Parameters'
DELETE_USER_SAVED_SETTING_TEXT = 'Delete User Saved Setting'
DEMUCS_TEXT = 'Demucs'
DENOISE_OUTPUT_TEXT = 'Denoise Output'
DEVERB_VOCALS_TEXT = 'De-reverb Vocals'
DONE_TEXT = 'Done'
DOWNLOAD_CENTER_TEXT = 'Download Center'
DOWNLOAD_CODE_TEXT = 'Download Code'
DOWNLOAD_LINKS_TEXT = 'Download Link(s)'
DOWNLOAD_UPDATE_IN_APPLICATION_TEXT = 'Download Update in Application'
ENABLE_HELP_HINTS_TEXT = 'Enable Help Hints'
ENABLE_TTA_TEXT = 'Enable TTA'
ENABLE_VOCAL_SPLIT_MODE_TEXT = 'Enable Vocal Split Mode'
ENSEMBLE_NAME_TEXT = 'Ensemble Name'
ENSEMBLE_WAVFORMS_TEXT = 'Ensemble Waveforms'   # UVR5 spelt it Wavforms: the key is untouched, the surface reads right
ERROR_CONSOLE_TEXT = 'Error Console'
GENERAL_MENU_TEXT = 'General Menu'
GENERAL_PROCESS_SETTINGS_TEXT = 'General Process Settings'
GENERATE_MODEL_FOLDER_TEXT = 'Generate Model Folder'
HIGHEND_PROCESS_TEXT = 'High-End Process'
INPUT_CODE_TEXT = 'Input Code'
INPUT_STEM_NAME_TEXT = 'Input Stem Name'
INPUT_UNIQUE_STEM_NAME_TEXT = 'Input Unique Stem Name'
IS_INVERSE_STEM_TEXT = 'Is Inverse Stem'
KARAOKE_MODEL_TEXT = 'Karaoke Model'
ROFORMER_MODEL_TEXT = 'Roformer Model'
MANUAL_DOWNLOADS_TEXT = 'Manual Downloads'
MATCH_FREQ_CUTOFF_TEXT = 'Match Freq Cut-off'
MULTI_MODEL_PARAMETERS_TEXT = 'Model Parameters'
MODEL_INSTALLER_TEXT = 'Model Installer'
DEMUD_TEXT = 'Enable De-mudder'
APOLLO_MODEL_PARAMETERS_TEXT = 'Apollo Model Parameters'
MDXNET_MODEL_SETTINGS_TEXT = 'MDX-Net Model Settings'
MDXNET_TEXT = 'MDX-Net'
MODEL_PARAMETERS_CHANGED_TEXT = 'Model Parameters Changed'
MODEL_SAMPLE_MODE_SETTINGS_TEXT = 'Model Sample Mode Settings'
MODEL_TEST_MODE_TEXT = 'Model Test Mode'
MP3_BITRATE_TEXT = 'MP3 Bitrate'
NAME_SETTINGS_TEXT = 'Name Settings'
NO_DEFINED_PARAMETERS_FOUND_TEXT = 'No Defined Parameters Found'
NO_TEXT = 'No'
NORMALIZE_OUTPUT_TEXT = 'Normalize Output'
USE_DIRECTML_TEXT = 'Use DirectML'
NOT_ENOUGH_MODELS_TEXT = 'Not Enough Models'
NOTIFICATION_CHIMES_TEXT = 'Notification Chimes'
OPEN_APPLICATION_DIRECTORY_TEXT = 'Open Application Directory'
OPEN_LINK_TO_MODEL_TEXT = 'Open Link to Model'
OPEN_MODEL_DIRECTORY_TEXT = 'Open Model Directory'
OPEN_MODEL_FOLDER_TEXT = 'Open Model Folder'
OPEN_MODELS_FOLDER_TEXT = 'Open Models Folder'
PHASE_SHIFTS_TEXT = 'Phase Shifts'
POST_PROCESS_TEXT = 'Post-Process'
POST_PROCESS_THRESHOLD_TEXT = 'Post-Process Threshold'
PREPROCESS_MODEL_CHOOSE_TEXT = 'Pre-process Model'
PRIMARY_STEM_TEXT = 'Primary Stem'
MODEL_TYPE_TEXT = 'Set Model Type'
REFRESH_LIST_TEXT = 'Refresh List'
REMOVE_SAVED_ENSEMBLE_TEXT = 'Remove Saved Ensemble'
REPORT_ISSUE_TEXT = 'Report Issue'
RESET_ALL_SETTINGS_TO_DEFAULT_TEXT = 'Reset All Settings to Default'
RESTART_APPLICATION_TEXT = 'Restart Application'
SAMPLE_CLIP_DURATION_TEXT = 'Sample Clip Duration'
SAVE_ALIGNED_TRACK_TEXT = 'Save Aligned Track'
SAVE_ALL_OUTPUTS_TEXT = 'Save All Outputs'
SAVE_CURRENT_ENSEMBLE_TEXT = 'Save Current Ensemble'
SAVE_CURRENT_SETTINGS_TEXT = 'Save Current Settings'
SAVE_INSTRUMENTAL_MIXTURE_TEXT = 'Save Instrumental Mixture'
SAVE_SPLIT_VOCAL_INSTRUMENTALS_TEXT = 'Save Split Vocal Instrumentals'
SECONDARY_MODEL_TEXT = 'Secondary Model'
SECONDARY_PHASE_TEXT = 'Secondary Phase'
SECONDS_TEXT = 'Seconds'
SEGMENT_DEFAULT_TEXT = 'Segment Default'
TORCH_INFERENCE_MODE_TEXT = 'Inference Mode'
SEGMENT_SIZE_TEXT = 'Segment Size'
SEGMENTS_TEXT = 'Segments'
SELECT_DOWNLOAD_TEXT = 'Select Download'
SELECT_MODEL_PARAM_TEXT = 'Select Model Param'
SELECT_VOCAL_TYPE_TO_DEVERB_TEXT = 'Select Vocal Type to Deverb'
SELECTED_MODEL_PLACEMENT_PATH_TEXT = 'Selected Model Placement Path'
SETTINGS_GUIDE_TEXT = 'Settings Guide'
SAVE_TO_INPUT_PATH_TEXT = 'Save to Input Path'
SETTINGS_TEST_MODE_TEXT = 'Settings Test Mode'
SHIFT_CONVERSION_PITCH_TEXT = 'Shift Conversion Pitch'
SHIFTS_TEXT = 'Shifts'
SILENCE_MATCHING_TEXT = 'Silence Matching'
SPECIFY_MDX_NET_MODEL_PARAMETERS_TEXT = 'Specify MDX-Net Model Parameters'
SPECIFY_PARAMETERS_TEXT = 'Specify Parameters'
SPECIFY_VR_MODEL_PARAMETERS_TEXT = 'Specify VR Model Parameters'
SPECTRAL_INVERSION_TEXT = 'Spectral Inversion'
SPECTRAL_MATCHING_TEXT = 'Spectral Matching'
SPLIT_MODE_TEXT = 'Split Mode'
STEM_NAME_TEXT = 'Stem Name'
STOP_DOWNLOAD_TEXT = 'Stop Download'
SUPPORT_UVR_TEXT = 'Support UVR'
TRY_MANUAL_DOWNLOAD_TEXT = 'Try Manual Download'
UPDATE_FOUND_TEXT = 'Update Found'
ROLLBACK_FOUND_TEXT = 'Roll Back'
USER_DOWNLOAD_CODES_TEXT = 'User Download Codes'
UVR_BUY_ME_A_COFFEE_LINK_TEXT = "UVR 'Buy Me a Coffee' Link"
UVR_ERROR_LOG_TEXT = 'UVR Error Log'
UVR_PATREON_LINK_TEXT = 'UVR Patreon Link'
VOCAL_DEVERB_OPTIONS_TEXT = 'Vocal Deverb Options'
VOCAL_SPLIT_MODE_OPTIONS_TEXT = 'Vocal Split Mode Options'
VOCAL_SPLIT_OPTIONS_TEXT = 'Vocal Split Options'
VOLUME_COMPENSATION_TEXT = 'Volume Compensation'
VR_51_MODEL_TEXT = 'VR 5.1 Model'
VR_ARCH_TEXT = 'VR Arch'
WAV_TYPE_TEXT = 'WAV Type'
CUDA_NUM_TEXT = 'GPU Device'
WINDOW_SIZE_TEXT = 'Window Size'
YES_TEXT = 'Yes'
VERIFY_INPUTS_TEXT = 'Verify Inputs'
AUDIO_INPUT_TOTAL_TEXT = 'Audio Input Total'
MDX23C_ONLY_OPTIONS_TEXT = 'Multi-Network Only Options'
PROCESS_STARTING_TEXT = 'Process starting... '
MISSING_MESS_TEXT = 'is missing or corrupted.'
SIMILAR_TEXT = 'are the same.'
LOADING_VERSION_INFO_TEXT = 'Loading version information...'
CHECK_FOR_UPDATES_TEXT = 'Check for Updates'
RESTART_TO_UPDATE_TEXT = 'Restart to Update'
INFO_UNAVAILABLE_TEXT = 'Information unavailable.'
UPDATE_CONFIRMATION_TEXT = 'Are you sure you want to continue?\n\nThe application will need to be restarted.\n'
BROKEN_OR_INCOM_TEXT = 'Broken or Incompatible File(s) Removed. Check Error Log for details.'
BMAC_UVR_TEXT = 'UVR "Buy Me a Coffee" Link'
MDX_MENU_WAR_TEXT = '(Leave this setting as is if you are unsure.)'
NO_FILES_TEXT = 'No Files'
CHOOSE_INPUT_TEXT = 'Choose Input'
OPEN_INPUT_DIR_TEXT = 'Open Input Directory'
BATCH_PROCESS_MENU_TEXT = 'Batch Process Menu'
TEMP_FILE_DELETION_TEXT = 'Temp File Deletion'
VOCAL_SPLITTER_OPTIONS_TEXT = 'Vocal Splitter Options'
WAVEFORM_ENSEMBLE_TEXT = 'Waveform Ensemble'
SELECT_INPUT_TEXT = 'Select Input'
SELECT_OUTPUT_TEXT = 'Select Output'
TIME_CORRECTION_TEXT = 'Time Correction'
UVR_LIS_INFO_TEXT = 'UVR License Information'
ADDITIONAL_RES_CREDITS_TEXT = 'Additional Resources & Credits'
SAVE_INST_MIXTURE_TEXT = 'Save Instrumental Mixture'
DOWNLOAD_UPDATE_IN_APP_TEXT = 'Download Update in Application'
WAVE_TYPE_TEXT = 'WAV TYPE'
SELECTED_MODEL_PLACE_PATH_TEXT = 'Selected Model Placement Path'
DONE_MENU_TEXT = 'Done'
OK_TEXT = 'Ok'
ENSEMBLE_WARNING_NOT_ENOUGH_SHORT_TEXT = 'Not Enough Models'
ENSEMBLE_WARNING_NOT_ENOUGH_TEXT = 'An ensemble needs at least two models. Please select two or more before you save it.'
NOT_ENOUGH_ERROR_TEXT = 'Not enough files to process.\n'
INVALID_FOLDER_ERROR_TEXT = ('Invalid Folder', 'The output path you chose is not a folder UVR can use. Please choose another one.')
INVALID_FOLDER_ERROR_UNWRITABLE_TEXT = ('Folder Not Writable', 'UVR cannot save files to the selected folder. It may be read-only, or you may not have permission to write there.')
GET_DL_VIP_CODE_TEXT = 'Obtain codes by visiting one of the following links below.\nFrom there you can donate, pledge, or just obtain the code!\n (Donations are not required to obtain VIP code)'
CONFIRM_RESTART_TEXT = ('Restart Confirmation', 'UVR will close and start again. Your current settings will be saved first.\n\nAre you sure you want to restart?')
ERROR_LOADING_FILE_TEXT = ('Error Loading the Following File', 'Raw Error Details')
LOADING_MODEL_TEXT = 'Loading model'
FULL_APP_SET_TEXT = 'Full Application Settings'
APOLLO_MODEL_FAIL_TEXT = 'Apollo model not valid.\n'
MODEL_INSTALLER_A_TEXT = 'This tool allows users to import models directly into UVR.\nUpon model selection, a separate configuration window will\nappear if it is not recognized by the application.'
ROLL_BACK_TEXT = 'Click Here to Roll Back'
INPUT_DIR_FAIL_TEXT = 'Output path is not writable. Using default save path...\n'
# fmt: on

# ---- strings UVR5 built conditionally or inline, kept here by hand ----
ENSEMBLE_OPTIONS_MAIN_LABEL = 'SAVED ENSEMBLES'   # UVR5's "ENSEMBLE OPTIONS": the Manual Ensemble tool's menu has that name
CHOOSE_MAIN_PAIR_MAIN_LABEL = 'MAIN STEM PAIR'
CHOOSE_ENSEMBLE_ALGORITHM_MAIN_LABEL = 'ENSEMBLE ALGORITHM'
CHOOSE_MANUAL_ALGORITHM_MAIN_LABEL = 'CHOOSE ALGORITHM'
SELECT_INPUT_MAIN_LABEL = 'Select Input'
SELECT_OUTPUT_MAIN_LABEL = 'Select Output'
START_PROCESSING = 'Start Processing'
WAIT_PROCESSING = 'Please wait...'
STOP_PROCESSING = 'Halting process, please wait...'
# Issue #1258: the builds run CUDA, ROCm, DirectML and Apple Silicon, so the text names no GPU vendor.
RUNS_LOCALLY_TEXT = 'UVR runs entirely on this computer. No audio is uploaded anywhere.'

ENSEMBLE_INPUT_RULE = "That name cannot be used. Please choose a name that follows these rules:\n\n1. Use only the letters A to Z, numbers, spaces and dashes.\n2. Keep it to 25 characters or fewer.\n3. Start and end it with a letter or a number."
STEM_INPUT_RULE = "1. Only words with no spaces are allowed.\n2. No spaces, numbers, or special characters."
UNRECOGNIZED_MODEL = ("Unrecognized Model Detected",
                      " is a model UVR does not recognize yet.\n\nWould you like to enter its settings now? UVR needs them to run "
                      "the model correctly, and it will remember them for next time.")

# ---- Help window: Credits and Resources (UVR5 menu_help, verbatim) ----
CREDITS_TEXT = 'Credits'
RESOURCES_TEXT = 'Resources'
LICENSE_TEXT_TITLE = 'License'
ADDITIONAL_INFORMATION_TEXT = 'Additional Information'
NOT_AVAILABLE_OFFLINE_TEXT = 'Not available offline.'
CORE_UVR_DEVELOPERS_TEXT = 'Core UVR Developer'
SPECIAL_THANKS_TEXT = 'Special Thanks'
CREDIT_ANJOK07_NAME = 'Anjok07'
CREDIT_AUFR33_NAME = 'Aufr33'
CREDIT_AUFR33_TEXT = "A major model contributor. Your models and support have been a huge part of UVR's early success. Thank you!"
CREDIT_TSURUMESO_NAME = 'Tsurumeso'
CREDIT_TSURUMESO_TEXT = 'Developed the original VR Architecture AI code.'
CREDIT_KUIELAB_NAME = 'Kuielab & Woosung Choi'
CREDIT_KUIELAB_TEXT = 'Developed the original MDX-Net AI code.'
CREDIT_DEMUCS_NAME = 'Adefossez & Demucs'
CREDIT_DEMUCS_TEXT = "Core developer of Facebook's Demucs Music Source Separation."
CREDIT_BAS_CURTIZ_NAME = 'Bas Curtiz'
CREDIT_BAS_CURTIZ_TEXT = 'Designed the official UVR logo, icon, banner, splash screen.'
CREDIT_DILANBOSKAN_NAME = 'DilanBoskan'
CREDIT_DILANBOSKAN_TEXT = 'Your contributions at the start of this project were essential to the success of UVR. Thank you!'
CREDIT_JARREDOU_NAME = 'jarredou'
CREDIT_JARREDOU_TEXT = 'Created the BigShifts method. A major contributor to the community.'
CREDIT_COMMUNITIES_NAME = 'Audio Separation and CC Karaoke & Friends Discord Communities'
CREDIT_COMMUNITIES_TEXT = 'Thank you for the support!'
NETWORKS_CREDITS_TEXT = 'Separation Networks'
CREDIT_ZFTURBO_TEXT = 'Created the MSST repository, a useful framework for training many of the separation models UVR supports.'
CREDIT_LUCIDRAINS_TEXT = 'Wrote the open source BS-RoFormer and Mel-Band RoFormer code.'
CREDIT_COAUTHORS_TEXT = '{0} and co-authors'
CREDITS_LICENSE_NOTE_TEXT = 'Every library and program UVR uses is listed with its authors on the License page.'
# Credits: the networks UVR's architectures come from, and the people whose
# models the Download Center offers. UVR brings their work together. It is theirs.
NETWORKS_AND_RESEARCH_TEXT = 'Networks and Research'
MODEL_AUTHORS_TEXT = 'Model Authors'
CREDIT_BY_TEXT = 'By {0}.'
# (name, page or None, what they made). The pages are the ones the model catalog records.
MODEL_AUTHOR_CREDITS = (
    ('ZFTurbo', 'https://github.com/ZFTurbo/Music-Source-Separation-Training',
     'The MDX23C, SCNet and BS-Polarformer models, MVSep, and the training code many of the newer networks follow.'),
    ('viperx', None, 'BS-Roformer and Mel-Band Roformer vocal models.'),
    ('Kimberley Jensen', 'https://huggingface.co/KimberleyJSN/melbandroformer',
     'Kim Vocal 1 and 2, Kim Inst and MelBand Roformer Kim.'),
    ('unwa', 'https://huggingface.co/pcunwa', 'BS-Roformer and Mel-Band Roformer models.'),
    ('Gabox', 'https://huggingface.co/GaboxR67/MelBandRoformers', 'Mel-Band Roformer models.'),
    ('jarredou', None, 'DrumSep, with Aufr33.'),
    ('anvuew', 'https://huggingface.co/anvuew', 'BS-Roformer karaoke and dereverb models.'),
    ('gilliaan', 'https://huggingface.co/gilliaan/Stereoize-Models', 'The Duality and Stereoize models.'),
    ('wesleyr36', None, 'The phantom center and similarity models.'),
    ('Lambda001', 'https://huggingface.co/Lambda001/BandSplitPolarFormers', 'BS-Polarformer solo voice models.'),
    ('XLANCE Lab', 'https://huggingface.co/chenxie95/xlance-msr-ckpt', 'The xlance MSR models.'),
    ('GiantAILab', 'https://huggingface.co/GiantAILab/YingMusic-SVC', 'BS-Roformer Karaoke 3 Stem.'),
    ('FoxJoy', None, 'De-echo, de-reverb and denoise models.'),
    ('drypaint', None, 'VR6 bass and soprano models.'),
    ('aname', None, 'SCNet Huge 4 Stem.'),
    ('Cyru5', 'https://huggingface.co/Cyru5/MedleyVox', 'MedleyVox vocal weights.'),
    ('pitbulldale305', 'https://huggingface.co/pitbulldale305/pitbull_UniverSR_EDM_epoch206', 'A UniverSR checkpoint for EDM.'),
)
RESOURCE_GITHUB_TITLE = 'Ultimate Vocal Remover (Official GitHub)'
RESOURCE_GITHUB_TEXT = 'You can find updates, report issues, and give us a shout via our official GitHub.'
RESOURCE_XMINUS_TITLE = 'X-Minus AI'
RESOURCE_XMINUS_TEXT = ('Many of the models provided are also on X-Minus.\n'
                        'X-Minus benefits users without the computing resources to run the GUI or models locally.')
RESOURCE_MVSEP_TITLE = 'MVSep'
RESOURCE_MVSEP_TEXT = ('Some of our models are also on MVSep.\n'
                       'Click the link above for a list of some of the best settings \n'
                       'and model combinations recorded by fellow UVR users.\n'
                       'Special thanks to ZFTurbo for all his work on MVSep!')
# X-Minus and MVSep are other people's sites: said under each of them, so nobody takes them for UVR's own
RESOURCE_NOT_UVR_TEXT = ('{0} is an independent site. It is not run by UVR or Anjok07, and it is not part of the UVR '
                         'brand or trademark. It is listed here only as a resource.')
# X-Minus and UVR Online are somebody else's (no name here), and UVR Online uses the UVR name with permission
RESOURCE_XMINUS_NOTE_TEXT = ('X-Minus and UVR Online (uvronline.app) are sister sites, run by a trusted developer. They are '
                             'independent: they are not run by Anjok07 and are not part of the UVR repository or trademark. '
                             'UVR Online is the only site outside our own that has permission to use the UVR name. '
                             'They are listed here as a resource.')
RESOURCE_FFMPEG_TITLE = 'FFmpeg'
RESOURCE_FFMPEG_TEXT = ('UVR relies on FFmpeg for processing non-WAV audio files.\n'
                        'If you are missing FFmpeg, please see the installation guide via the link provided.')
RESOURCE_RUBBERBAND_TITLE = 'Rubber Band Library'
RESOURCE_RUBBERBAND_TEXT = ('UVR uses the Rubber Band library for the Time Stretch and Change Pitch tools.\n'
                            'You can get more information on it via the link provided.')
RESOURCE_MATCHERING_TITLE = 'Matchering'
RESOURCE_MATCHERING_TEXT = ('UVR uses the Matchering library for the "Matchering" Audio Tool.\n'
                            'You can get more information on it via the link provided.')
RESOURCE_BMAC_TITLE = 'Official UVR BMAC'
RESOURCE_BMAC_TEXT = 'If you wish to support and donate to this project, click the link above!'

# ---- Help window: license (UVR5 LICENSE_OS_SPECIFIC_TEXT and LICENSE_TEXT. The second paragraph of
# LICENSE_TEXT is UVR6's own: what the MIT license covers and what it does not) ----
THIRD_PARTY_HEADING = 'Libraries, Programs and Networks'
THIRD_PARTY_INTRO = ('UVR is built on the work below. None of it is covered by the UVR license. Each entry belongs to its '
                     'authors and has its own license. Follow a link for the project and its terms.')
THIRD_PARTY_LIBRARIES = 'Libraries'
THIRD_PARTY_PROGRAMS = 'Programs, Runtimes and Fonts'
THIRD_PARTY_NETWORKS = 'Networks and Research Code'
THIRD_PARTY_MODELS = ('Models are not part of UVR. Each model you download belongs to its authors, and its license is shown '
                      'in the Download Center.')
THIRD_PARTY_BY = 'by {0}'
THIRD_PARTY_LICENSE = 'License: {0}'
LICENSE_OS_SPECIFIC_TEXT_MACOS = ('• This application is intended for those running macOS Catalina and above.\n'
                                  '• Application functionality for systems running macOS Mojave or lower is not guaranteed.\n'
                                  '• Application functionality for older or budget Mac systems is not guaranteed.\n\n')
LICENSE_OS_SPECIFIC_TEXT_LINUX = ('• This application is intended for those running Linux Ubuntu 18.04+.\n'
                                  '• Application functionality for systems running other Linux platforms is not guaranteed.\n'
                                  '• Application functionality for older or budget systems is not guaranteed.\n\n')
LICENSE_OS_SPECIFIC_TEXT_WINDOWS = ('• This application is intended for those running Windows 10 or higher.\n'
                                    '• Application functionality for systems running Windows 7 or lower is not guaranteed.\n'
                                    '• Application functionality for Intel Pentium & Celeron systems is not guaranteed.\n\n')
LICENSE_OS_SPECIFIC_TEXTS = {
    "Darwin": LICENSE_OS_SPECIFIC_TEXT_MACOS,
    "Linux": LICENSE_OS_SPECIFIC_TEXT_LINUX,
    "Windows": LICENSE_OS_SPECIFIC_TEXT_WINDOWS,
}
from uvr6.constants import OPERATING_SYSTEM as _OPERATING_SYSTEM  # noqa: E402 (the only import this catalog needs)

LICENSE_OS_SPECIFIC_TEXT = LICENSE_OS_SPECIFIC_TEXTS.get(_OPERATING_SYSTEM, "")
# UVR5 LICENSE_TEXT(version, patch) as a format template: {0} version, {1} patch, {2} LICENSE_OS_SPECIFIC_TEXT.
LICENSE_TEXT = ('Current Application Version: Ultimate Vocal Remover {0}\n'
                'Current Patch Version: {1}\n\n'
                'Copyright (c) 2022 Ultimate Vocal Remover\n\n'
                'UVR is free and open source. The MIT license at the end of this page covers the\n'
                'UVR code only. It does not cover the libraries UVR runs on, or the networks and\n'
                'models it can use. Each of those belongs to its authors and has its own license.\n'
                'They are listed on this page under Libraries, Programs and Networks.\n\n'
                'UVR is meant to be a Swiss Army knife for audio: one free tool that brings the\n'
                'work of many authors together so that anyone can use it. Please credit us if you\n'
                'use our code for projects unrelated to UVR, and credit the authors of the\n'
                'libraries, networks and models you use through it.\n\n{2}'
                'This bundle contains the UVR interface, Python, PyTorch, and other\n'
                'dependencies needed to run the application effectively.\n\n'
                'Website Links: This application, System or Service(s) may contain links to\n'
                'other websites and downloads, and they are solely provided to you as an\n'
                'additional convenience. You understand and acknowledge that by clicking\n'
                'or activating such links you are accessing a site or service outside of\n'
                'this application, and that we do not screen, review, approve, or otherwise\n'
                'endorse any content or information contained in these linked websites.\n'
                'You acknowledge and agree that we, our affiliates and partners are not\n'
                'responsible for the contents of any of these linked websites, including\n'
                'the accuracy or availability of information provided by the linked websites,\n'
                'and we make no representations or warranties regarding your use of\n'
                'the linked websites.\n\n'
                'This application is MIT Licensed\n\n'
                'Permission is hereby granted, free of charge, to any person obtaining a copy\n'
                'of this software and associated documentation files (the "Software"), to deal\n'
                'in the Software without restriction, including without limitation the rights\n'
                'to use, copy, modify, merge, publish, distribute, sublicense, and/or sell\n'
                'copies of the Software, and to permit persons to whom the Software is\n'
                'furnished to do so, subject to the following conditions:\n\n'
                'The above copyright notice and this permission notice shall be included in all\n'
                'copies or substantial portions of the Software.\n\n'
                'THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR\n'
                'IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,\n'
                'FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE\n'
                'AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER\n'
                'LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT\n'
                'OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.\n')
