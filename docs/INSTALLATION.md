# Installing UVR6

UVR6 needs a 64-bit version of Windows 10 or Windows 11. All downloads are on the [release page](https://github.com/Anjok07/ultimatevocalremovergui/releases/latest).

## Which Installer Is Mine?

| Installer | Graphics Cards | Download Size |
|---|---|---|
| **UVR6** | NVIDIA GeForce GTX 900 series up to RTX 40 series. Also the one to pick if your computer has no supported graphics card. UVR then runs on the processor. | About 1.8 GB, one file |
| **UVR6 for RTX 50 Series** | NVIDIA GeForce RTX 50 series | About 1.9 GB, in two files |
| **UVR6 for AMD Radeon** | AMD Radeon RX 7000 and RX 9000 series | About 3.1 GB, in three files |
| **UVR6 DirectML** | Older AMD Radeon cards (RX 400 up to RX 6000 series) and Intel Arc | About 350 MB, one file |

Please Note:
- If an installer comes in more than one file, download all of its files into the same folder, then run the .exe file.
- If you pick an installer that doesn't match your card, Setup tells you which one does before anything is installed.
- DirectML is slower than the NVIDIA and AMD Radeon versions. If you have an NVIDIA card, use the regular UVR6 installer.
- This is the first time UVR has run on AMD Radeon cards through ROCm. So far it has been tested on one card, an RX 9070 XT.

## Windows May Show a Warning

The installers are not signed yet, so Windows may say "Windows protected your PC" when you start one. Click **More info**, then **Run anyway**.

Please only download UVR from the release page or from [ultimatevocalremover.com](https://ultimatevocalremover.com). Those are the only official downloads. To make sure a file is the one I uploaded, compare it with the checksums on the release page.

## UVR5 Stays

You can have UVR5 and UVR6 installed side by side. Installing UVR6 does not remove or change UVR5.

UVR6 installs in its own folder, so your UVR5 models and settings are not in it at first. UVR6 asks once, the first time it opens on a computer with UVR5, whether you'd like to bring them over. You can also do it later with **Bring Over from UVR5** on the General page of the Settings Guide (the wrench button). Nothing in UVR5 is changed, moved or deleted.

## Your First Start

One model comes with every installer: **UVR-MDX-NET Inst HQ 5**. It's already chosen when UVR6 opens for the first time, so you can separate a song right away.

1. **Select Input:** choose a song, several songs or a whole folder.
2. **Select Output:** choose the folder the stems will be saved to.
3. **Choose Model:** keep the one that's there, or open the list and choose Download More Models to get others from the Download Center.
4. **Start Processing.**

When it's done, the Play button beside Start Processing opens the Finished Results player, where you can listen to the stems and mix them.

Please Note:
- The other models are downloaded from the Download Center inside UVR6, so plan for extra disk space.
- The installer has a check box, **Add UVR to the command line (PATH)**. It's off unless you tick it. See the [command line guide](COMMAND_LINE.md).
- Everything runs on your own computer. Your audio never leaves it.

## Mac and Linux

Mac follows shortly after. Linux comes after the Mac version. Until then, UVR v5.6 is the one to use there: [UVR v5.6 downloads](https://github.com/Anjok07/ultimatevocalremovergui/releases/tag/v5.6).
