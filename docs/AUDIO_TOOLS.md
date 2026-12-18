# Audio Tools

The Audio Tools work on audio without separating a song into stems. Choose **Audio Tools** under the banner, then pick a tool in the Choose Audio Tool list. Each tool shows its own controls.

This page only says what each tool is for. The Help Guide inside UVR6 (the question mark button, or F1) explains every one of them step by step.

## The Fourteen Tools

- **Manual Ensemble:** merges files you already have, using an ensemble algorithm. Batch Manual Ensemble does the same for whole folders of stems, song by song.
- **Time Stretch:** changes the speed without changing the pitch.
- **Change Pitch:** changes the pitch, with or without changing the speed.
- **Align Inputs:** lines Track B up in time with Track A, and can save the difference between them. With a song as Track A and its instrumental as Track B, the difference is the vocal. When the two were mastered differently, EQ Matching evens out their tone first, and EQ Method gives it a second way to measure that tone.
- **Key & Tempo Match:** puts Track A in the key and tempo of Track B.
- **AutoMashup:** remixes one song with parts of other songs, matched to its key and tempo. You can listen to the remix, try another version, and save the one you like.
- **Matchering:** masters a target file so it sounds like a reference file.
- **Apollo Restore:** repairs audio damaged by lossy compression, such as a low bitrate MP3. When the top end of a file is damaged, Cutoff takes it away first, and Apollo rebuilds it.
- **Phase Swapper:** copies the phase (the timing of the sound waves) of a reference file onto a target file. Scale Factor sets how strong the swap is.
- **Separate Voices (MedleyVox):** splits two singing voices out of one recording.
- **Upscale Audio (UniverSR):** rebuilds the missing high frequencies of a recording that was cut off at the top.
- **Denoise Recording (Historical):** removes hiss, crackle and rumble from an old recording.
- **Upscale Audio (AudioSR):** also rebuilds missing high frequencies, with a larger, slower model. Its Cutoff finds where the real sound ends by itself, or you can pick or type your own, such as 12.5 kHz.
- **Audio to MIDI:** writes down the notes of a song or a stem as a MIDI file.

Please Note:
- Align Inputs, Key & Tempo Match, Matchering and Phase Swapper work on two files.
- Apollo Restore, Separate Voices, both Upscale Audio tools and Denoise Recording each need a model. You get them in the Download Center. Use the Model Family filter to find them.
- Time Stretch, Change Pitch and Key & Tempo Match use Rubber Band, which comes with UVR6.
- The Audio Tools are not on the command line yet.

## Audio to MIDI

Audio to MIDI listens to the file and writes down what is played: which notes, when they start and stop, and on which instrument. The result is saved in your output folder as `<name>_(MIDI).mid`, and you can open it in a DAW or a notation program.

A clean stem gives a far better result than a full mix. Separate the song first, or turn on Stem-aware in the Advanced Controls drawer and UVR does it for you. Expect mistakes on busy mixes. The MIDI file is a strong starting point, not a finished score.

After a run, the Play button opens a listening copy of the MIDI file in the Finished Results player, so you can hear what was written.

### Getting the Model

MuScriptor comes in three sizes. Medium is the one to start with. Small is the practical choice on a computer with only a processor. Large is a 5.1 GB file that needs a graphics card with plenty of memory, and it's slow on the processor alone.

The Download Center lists all three, but it can't download them for you, because their makers ask every user to accept their terms. To get one:

1. Open the page of the size you want in your browser: huggingface.co/MuScriptor/muscriptor-small, huggingface.co/MuScriptor/muscriptor-medium or huggingface.co/MuScriptor/muscriptor-large. Sign in to Hugging Face. Make an account if you don't have one.
2. Accept the conditions on that page.
3. Open the Files tab and download model.safetensors.
4. In UVR, open the model list of this tool and choose Install Model. Click Manual, press Choose Model File... and pick the file you downloaded. Then press Install.

The model then shows in the list as MuScriptor_Small, MuScriptor_Medium or MuScriptor_Large.

Please Note: The model is for non-commercial use only, and you may only transcribe music you have the rights to. Both are conditions of its makers.
