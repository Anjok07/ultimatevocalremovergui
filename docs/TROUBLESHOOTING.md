# Troubleshooting

The Help Guide inside UVR6 has a Troubleshooting section with more than is listed here. To open it, click the question mark button or press F1.

## Windows Says "Windows protected your PC"

The installers are not signed yet, so Windows may show this when you start one. Click **More info**, then **Run anyway**. Please only download UVR from the [release page](https://github.com/Anjok07/ultimatevocalremovergui/releases/latest) or from one of our official websites: [uvr6.ai](https://uvr6.ai), [ultimatevocalremover.com](https://ultimatevocalremover.com) and [ultimatevocalremover.ai](https://ultimatevocalremover.ai).

## Setup Says the Installer Doesn't Match My Card

Each installer is made for one group of graphics cards. If you pick one that doesn't match your card, Setup tells you which one does before anything is installed. See [Installation](INSTALLATION.md) for the list.

## GPU Conversion Is Grayed Out

UVR found no graphics card it can use, so it runs on the processor (CPU), which is slower. Each kind of card needs the version of UVR made for it:

- **NVIDIA:** the regular version of UVR. The RTX 50 series has its own installer. If you have the right version and it's still grayed out, update the card's driver and restart UVR.
- **AMD Radeon:** the AMD version for the RX 7000 and RX 9000 series, and the DirectML version for older cards. The AMD version can also use RX 6000 and RX 5000 cards, but that's experimental.
- **Intel:** the DirectML version.

The DirectML version needs Windows 10 version 2004 or newer, or Windows 11. On an older Windows, UVR tells you when it opens and uses the processor.

## The Graphics Card Runs Out of Memory

A separation or an ensemble doesn't end in an error. UVR lowers the batch size and runs the model again, and if nothing smaller is left, it finishes the job on the processor. That's slower, but the run finishes. The console reports each step.

To keep your runs on the graphics card, where they are faster:

1. Close other programs that use the graphics card.
2. Choose the Conservative Memory profile on the General page of the Settings Guide.

## GPU Safe Mode

If your screen went black, your computer restarted, or UVR6 froze during a run on your graphics card, try GPU Safe Mode. You'll find it in the Settings Guide on the General page, under Performance Profile. It processes one piece at a time, keeps UVR6 within the graphics memory that was free when the run began, and lets the card rest between pieces.

GPU Safe Mode never changes the sound. It only costs time, roughly a quarter more. It can't fix a failing power supply or a faulty driver, but it lowers the load so those problems are less likely to show up.

## The Logs

If something goes wrong, UVR6 keeps two logs that tell us what happened. Both are in the Settings Guide, which you open with the wrench button or Ctrl+, (Control and the comma key).

- **Error Log:** after an error, this page shows the message, the technical details and the settings you were using. Copy Log puts it on your clipboard, and Save Log... saves it to a text file.
- **Process Log:** a record of your recent runs. It shows the model, the device, how long each step took and how each run ended. It's most helpful when a run was slow or behaved strangely.

Both logs are always in English, whatever language UVR6 is set to, so we can read them when you send them.

**Save Logs for Support**, on the General page of the Settings Guide, puts every log and the crash report in one zip file. Your settings are in it too, so the problem can be repeated, and your Windows user name is taken out of every path. Nothing is sent by UVR.

Please Note: The logs name the files and folders you processed. Look inside the zip first if that matters to you.

## Reporting an Issue

Please report issues on the [GitHub Issues](https://github.com/Anjok07/ultimatevocalremovergui/issues) page and include:

1. The zip file from Save Logs for Support.
2. The model and the settings you used.
3. Your version of Windows or macOS, and your graphics card or Mac.
4. Which download you used (for example, UVR6 for AMD Radeon).

The more detail you give, the faster we can find the problem. An issue without the logs is very hard to track down.
