# Faster multi-GPU over PCIe: turning on P2P

**P2P** ("peer-to-peer") lets your graphics cards copy data straight to each other. Without it, every copy goes through the computer's main memory first. NVIDIA's normal driver switches P2P off on GeForce cards, so this page shows how to turn it on, step by step, on [a normal PC](#turn-it-on-normal-pc-bare-metal) and in [a Proxmox virtual machine](#turn-it-on-proxmox-virtual-machine).

**It is optional.** Every multi-card recipe here works without P2P.

> Sent here by a message or a file that says "§5" or "§7"? Those sections moved to the full reference: [the table at the end](#looking-for-a-section-number) says where each one is now.

## Do I need this?

| Your setup | Answer |
|---|---|
| One graphics card | No. |
| Your cards are joined by an NVLink bridge | No, NVLink already does this job, and faster. (If only some of your cards are bridged, QEngine also uses P2P between the others. vLLM and SGLang use only the bridge.) |
| You only run llama.cpp | No. It made no measurable difference there. |
| Two or more cards with vLLM, SGLang or QEngine | Worth considering. They start using P2P by themselves once the driver allows it. (So do some two-card Strata and Maya recipes.) |

**What you gain:** long prompts are read faster. Answers are written at about the same speed.

| Measured on two RTX 3090s | Reading a 10,000-token prompt | Writing the answer |
|---|---|---|
| Normal PC, vLLM ([#922](https://github.com/noonghunna/club-3090/issues/922)) | 14% faster | no clear change |
| Proxmox, SGLang, a community rig ([#1453](https://github.com/noonghunna/club-3090/issues/1453)) | 22% faster | 6–7% faster |
| Proxmox, SGLang, our own rig | 34–59% faster | no clear change |

## Is it already on?

```bash
nvidia-smi topo -p2p r
```

| Between your cards you see | It means |
|---|---|
| `OK` | The driver allows P2P. Go to [Check that it really works](#check-that-it-really-works). |
| `CNS` or `NS` | The driver refuses. This is the normal starting point, and what this page fixes. |
| `GNS` | Usually the card's memory window (BAR1) is too small. The steps below check it. |

## Can my computer do it?

| | |
|---|---|
| **Cards** | RTX 30, 40 and 50 series. Not RTX 20. All cards must be of the same generation: mixing them (say a 3090 with a 5090) needs an extra patch that this guide doesn't cover. |
| **Motherboard** | Needs **Resizable BAR** and **Above 4G Decoding** in the BIOS. |
| **System** | Linux that you control. Not Windows or WSL2, and not rented cloud containers: you can't change the driver there. |
| **Two processors** | If `nvidia-smi topo -m` shows `SYS` between two cards, they hang off different CPUs. The driver's author shows this working on a dual-EPYC server; we haven't tested it. |

**What has been tested**, all with driver **610.57.04**, the version these steps install:

| Computer | Cards | Result |
|---|---|---|
| Proxmox VM, Ubuntu 24.04 (our rig) | RTX 3090 ×2, later ×4 | works, in daily use since September 2026 |
| Proxmox VM, Ubuntu 24.04 ([#1454](https://github.com/noonghunna/club-3090/discussions/1454)) | RTX 3090 ×3 | works |
| Normal PC, Ubuntu 26.04 ([#1332](https://github.com/noonghunna/club-3090/issues/1332)) | RTX 3090 Ti + 3090 | works, but only with the safety setting in [step 5](#step-5-switch-on-the-safety-setting) |

We also ran the install and undo commands below in Ubuntu 24.04 containers, starting with no NVIDIA driver, Ubuntu's 580 and NVIDIA's 620. Each time they built the same driver files as on our rig. The driver also builds on Ubuntu's newer desktop kernel (7.0). We don't have a normal PC to try the whole guide on, so if you use it on one, or with other cards, please [tell us how it went](https://github.com/noonghunna/club-3090/discussions).

## Read this first: the risks

- **It replaces part of your graphics driver with an unofficial one**, from the community project [aikitoria/open-gpu-kernel-modules](https://github.com/aikitoria/open-gpu-kernel-modules). NVIDIA doesn't support it.
- **On a few computers it caused wrong answers or a sudden restart.** It stopped each time once an extra vLLM feature, which switches itself on with P2P, was turned off. Step 5 turns it off for you.
- **A driver update can undo it.** Step 1 locks the driver version to prevent that.
- **Have a way back in.** Make sure you can reach the computer over SSH in case the screen stays black, and back up anything you can't lose. On Proxmox, shut the VM down and take a snapshot.

## Turn it on: normal PC (bare metal)

1. **In the BIOS**, enable **Above 4G Decoding** and **Resizable BAR** (also called Re-Size BAR or Smart Access Memory).

2. **Set the IOMMU to passthrough.** Open the boot settings with `sudo nano /etc/default/grub` and add this inside the quotes of the line `GRUB_CMDLINE_LINUX_DEFAULT="…"`:

   - AMD processor: `amd_iommu=on iommu=pt`
   - Intel processor: `intel_iommu=on iommu=pt`

   Then run `sudo update-grub` and restart. Afterwards `cat /proc/cmdline` should show `iommu=pt`. This also lets devices reach memory more freely, so don't plug in hardware you don't trust.

3. **Check the memory window** of each card:

   ```bash
   nvidia-smi -q -d MEMORY | grep -A1 BAR1
   ```

   `Total` must be at least as large as the card's memory: a 24 GB RTX 3090 shows `32768 MiB`. If it says `256 MiB`, Resizable BAR isn't active yet; see [Common problems](#common-problems).

4. Go on to [Install the P2P driver](#install-the-p2p-driver).

## Turn it on: Proxmox virtual machine

The new driver goes **inside the VM**, not on the Proxmox host. The host only needs the right settings.

1. **In the computer's BIOS**, enable **Above 4G Decoding**, **Resizable BAR** and the **IOMMU** (called VT-d on Intel).

2. **On the Proxmox host**, the GPUs must already be passed through to the VM. If they aren't, follow [Proxmox's own guide](https://pve.proxmox.com/wiki/PCI_Passthrough) first. `cat /proc/cmdline` on the host should show `iommu=pt`.

3. **Check the VM's settings** in `/etc/pve/qemu-server/<vm number>.conf`. These lines matter; the addresses are examples, keep your own:

   ```ini
   bios: ovmf
   machine: q35
   cpu: host
   hostpci0: 0000:01:00,pcie=1
   hostpci1: 0000:02:00,pcie=1
   ```

   If you once added `x-nv-gpudirect-clique` from another guide, remove it. On our rig it made the driver say `OK` while no data arrived. You also don't need to change any ACS setting.

4. **Shut the VM down fully and start it again** from Proxmox. A restart from inside the VM doesn't apply these settings.

5. **Inside the VM**, check the memory window of each card:

   ```bash
   nvidia-smi -q -d MEMORY | grep -A1 BAR1
   ```

   A 24 GB RTX 3090 should show `32768 MiB`. If it says `256 MiB`, Resizable BAR is still off **on the host**: the VM can only show what the host gives it.

6. Go on to [Install the P2P driver](#install-the-p2p-driver), inside the VM.

## Install the P2P driver

The same steps for both, on **Ubuntu 24.04**, with one restart at the end. **Stop your models first:** from step 1 until that restart, no GPU program will start.

Also check Secure Boot with `mokutil --sb-state`. If it is enabled, the simplest way is to turn it off in the BIOS first (in a Proxmox VM: in the VM's own BIOS menu). Otherwise the new driver may be blocked.

On another Linux system the idea is the same, but these commands won't fit: see the [driver project's own steps](https://github.com/aikitoria/open-gpu-kernel-modules#how-to-use) and §5 of the [reference](PCIE_P2P_REFERENCE.md).

### Step 1: change to driver 610.57.04 and lock it

The P2P driver must match your NVIDIA driver **exactly**, so begin with a clean install of the tested version. First remove the driver you have now. apt lists what it will remove and asks before it does. Docker's GPU toolkit (`nvidia-container-toolkit`) isn't in that list and stays installed:

```bash
sudo apt purge $(dpkg-query -W -f '${db:Status-Status} ${binary:Package}\n' '*nvidia*' | awk '$1=="installed" && !/container/ {print $2}')
```

(If you installed your driver from a `.run` file, use `sudo nvidia-uninstall` instead.)

Then install 610.57.04 from NVIDIA's own package source and lock it:

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install -y nvidia-driver-pinning-610.57.04
sudo apt install -y --allow-downgrades nvidia-open build-essential git "linux-headers-$(uname -r)"
sudo apt-mark hold nvidia-dkms-open nvidia-kernel-source-open
dkms status
```

The last line must show `nvidia/610.57.04` with `installed`, and no other nvidia version. If it doesn't, stop here and read the messages above it.

The `pinning` package keeps apt on 610.57.04, and `hold` stops a small package update from overwriting the P2P version.

### Step 2: download the P2P version

```bash
git clone --branch 610.57.04-p2p-v3 https://github.com/aikitoria/open-gpu-kernel-modules.git ~/nvidia-p2p
cd ~/nvidia-p2p
git checkout 94b69ebc8980da5dc3385a2014b6310fd92be97b
```

The last line picks the exact version that we tested.

### Step 3: put it in place of the original

This keeps the original in a folder that ends in `-original`, so you can go back:

```bash
sudo dkms remove nvidia/610.57.04 --all
sudo mv /usr/src/nvidia-610.57.04 /usr/src/nvidia-610.57.04-original
sudo mkdir /usr/src/nvidia-610.57.04
git -C ~/nvidia-p2p archive HEAD | sudo tar -x -C /usr/src/nvidia-610.57.04

sudo tee /usr/src/nvidia-610.57.04/dkms.conf >/dev/null <<'CONF'
PACKAGE_NAME="nvidia"
PACKAGE_VERSION="610.57.04"
MAKE[0]="'make' -j$(nproc) KERNEL_UNAME=${kernelver} SYSSRC=${kernel_source_dir} modules"
CLEAN="'make' clean"
AUTOINSTALL="yes"
BUILT_MODULE_NAME[0]="nvidia"
BUILT_MODULE_LOCATION[0]="kernel-open/"
DEST_MODULE_LOCATION[0]="/kernel/drivers/char/drm"
BUILT_MODULE_NAME[1]="nvidia-modeset"
BUILT_MODULE_LOCATION[1]="kernel-open/"
DEST_MODULE_LOCATION[1]="/kernel/drivers/char/drm"
BUILT_MODULE_NAME[2]="nvidia-drm"
BUILT_MODULE_LOCATION[2]="kernel-open/"
DEST_MODULE_LOCATION[2]="/kernel/drivers/char/drm"
BUILT_MODULE_NAME[3]="nvidia-uvm"
BUILT_MODULE_LOCATION[3]="kernel-open/"
DEST_MODULE_LOCATION[3]="/kernel/drivers/char/drm"
BUILT_MODULE_NAME[4]="nvidia-peermem"
BUILT_MODULE_LOCATION[4]="kernel-open/"
DEST_MODULE_LOCATION[4]="/kernel/drivers/char/drm"
CONF
```

### Step 4: build it

This builds the driver for every Linux kernel you have installed, because the next restart may pick a newer one:

```bash
sudo dkms add nvidia/610.57.04
for k in $(ls /lib/modules); do
  [ -d "/lib/modules/$k/build" ] && sudo dkms install nvidia/610.57.04 -k "$k"
done
sudo update-initramfs -u -k all
ls -d /usr/src/nvidia-610.57.04/kernel-open
dkms status
```

The `ls` line must print the folder's name: only the P2P version has it. `dkms status` must show `nvidia/610.57.04` with `installed` for every kernel, and there must be no line with `Error!` above it. Otherwise don't restart yet: read the messages, or [go back](#go-back-to-the-original-driver).

### Step 5: switch on the safety setting

In your club-3090 folder:

```bash
bash scripts/settings.sh set DISABLE_CUSTOM_ALL_REDUCE=1
```

This turns off the vLLM feature behind the reported wrong answers and restarts. You keep the faster prompt reading. (On one two-card rig that feature also made writing 7–13% faster. To try it, first pass all the checks below, then `unset` the setting and repeat check 4.)

Then restart the computer (or the VM):

```bash
sudo reboot
```

## Check that it really works

An `OK` from the driver is only a promise, so do all four checks. The first two take seconds.

1. **The new driver is loaded.** The first command shows the driver on disk, the second the one that is running. Both must print the same code:

   ```bash
   modinfo -F srcversion nvidia
   cat /sys/module/nvidia/srcversion
   ```

   On Ubuntu's 6.8 kernel that code is `888A7DC6883FA08F21ADFCE`. Other kernels give another one.

2. **The driver allows P2P.** This must show `OK` between all cards:

   ```bash
   nvidia-smi topo -p2p r
   ```

3. **The data arrives correctly.** Stop your model first, then run this in your club-3090 folder. It takes about 15 seconds and must say `HEALTHY`. The `peer` and `host-staged` speeds below that show what P2P gains you:

   ```bash
   bash scripts/p2p-validate.sh --gpus 0,1
   ```

   It tests two cards at a time. With three or more cards, repeat it for the other pairs: `--gpus 0,2`, `--gpus 1,2` and so on. It needs a vLLM or SGLang image; if it complains about `python3` or finds no image, name one that `docker images` lists: `--image vllm/vllm-openai:v0.36.0`.

4. **Your model still answers properly.** Start the model you normally use, then run these and read an answer or two yourself:

   ```bash
   bash scripts/verify-full.sh
   bash scripts/bench.sh
   ```

`bash scripts/report.sh` then shows whether the running model uses P2P, on the line **Interconnect verdict**.

## Turn it off again

**Quick, keeping the driver:** save the line for your engine, then start the model again.

| Engine | Command |
|---|---|
| vLLM | `bash scripts/settings.sh set NVLINK_MODE=force_off` |
| SGLang | `bash scripts/settings.sh set NCCL_P2P_DISABLE=1` |
| QEngine | `bash scripts/settings.sh set QE_P2P=0`; for the DeepSeek recipes `bash scripts/settings.sh set DSV4_NOP2P=1` |

To undo that, use `unset` and the name, for example `bash scripts/settings.sh unset NVLINK_MODE`.

### Go back to the original driver

```bash
sudo dkms remove nvidia/610.57.04 --all
sudo rm -r /usr/src/nvidia-610.57.04
sudo mv /usr/src/nvidia-610.57.04-original /usr/src/nvidia-610.57.04
sudo dkms add nvidia/610.57.04
for k in $(ls /lib/modules); do
  [ -d "/lib/modules/$k/build" ] && sudo dkms install nvidia/610.57.04 -k "$k"
done
sudo update-initramfs -u -k all
sudo reboot
```

## After updates

- **New Linux kernel:** the P2P driver is rebuilt by itself. Before you restart, check that `dkms status` lists the new kernel. If it doesn't, install that kernel's headers, which starts the build: `sudo apt install linux-headers-<kernel version>`. After the restart, run checks 1 and 2 again.
- **New NVIDIA driver:** apt won't install one while 610.57.04 is locked. To move on, first go back to the original driver, then remove the lock (`sudo apt-mark unhold nvidia-dkms-open nvidia-kernel-source-open` and `sudo apt remove nvidia-driver-pinning-610.57.04`). The P2P project needs a [branch](https://github.com/aikitoria/open-gpu-kernel-modules/branches) with **exactly** the new driver's number. We have only tested 610.57.04.

## Common problems

| What you see | What to do |
|---|---|
| Still `CNS` or `NS` after the restart | If check 1 prints two different codes, the old driver was loaded: run `sudo update-initramfs -u -k all` and restart. If both are the same, repeat steps 3 and 4 and watch for errors. (If a folder ending in `-original` already exists, [go back](#go-back-to-the-original-driver) first.) |
| The memory window (BAR1) stays at `256 MiB` on a normal PC | Turn on Above 4G Decoding and Resizable BAR in the BIOS. If they are on, an older RTX 3090 may need a newer VBIOS from its manufacturer. Check with `sudo lspci -vv \| grep -A3 "Physical Resizable BAR"`: the `BAR 1` line lists the sizes the card supports. |
| The same in a Proxmox VM | Change the BIOS setting on the host, then shut the VM down fully and start it again. |
| Three or more cards in a VM, and one is missing or has a small window | On the host, first copy the VM's settings file somewhere safe: a mistake in this line can stop the VM from starting. Then add `args: -fw_cfg name=opt/ovmf/X-PciMmio64Mb,string=262144` to it. One tested rig used this; ours, with four cards, doesn't need it. |
| The graphics driver doesn't load at all, `nvidia-smi` fails | Secure Boot may be blocking it: check with `mokutil --sb-state`. The simplest fix is to turn Secure Boot off in the BIOS (in a Proxmox VM: in the VM's own BIOS menu). |
| vLLM hangs at the start and the model never loads | The driver says `OK`, but copies don't arrive. Run the "Turn it off again" line for vLLM to get going, then check 3. On RTX 50 cards, see §5 of the reference: one pair needed two extra driver options. |
| Wrong or garbled answers, or the computer restarts under load | Check the safety setting: `bash scripts/settings.sh get DISABLE_CUSTOM_ALL_REDUCE` must print `1`. If it does, turn P2P off and [open an issue](https://github.com/noonghunna/club-3090/issues) with the output of `bash scripts/report.sh`. |
| It works, but nothing got faster | Compare a long prompt, not a short chat. With llama.cpp, no gain is normal. If check 3 shows `peer` no faster than `host-staged` on a normal PC, turn off **ACS** in the BIOS if it has that option. Leave ACS alone on a Proxmox host. |

More symptoms are in §7a and §8 of the [full reference](PCIE_P2P_REFERENCE.md).

## Looking for a section number?

Messages, recipe files and other pages point to sections of this page by number. The numbers are unchanged in [PCIE_P2P_REFERENCE.md](PCIE_P2P_REFERENCE.md), which has the full details and measurements.

| Section | What it covers | Short version on this page |
|---|---|---|
| §0, §0a | The parts that must all work, and which ways of splitting a model benefit | [Do I need this?](#do-i-need-this) |
| §0b | Normal PC or virtual machine, and the pitfalls of each | [Normal PC](#turn-it-on-normal-pc-bare-metal), [Proxmox](#turn-it-on-proxmox-virtual-machine) |
| §0c | The switch for each engine | [Turn it off again](#turn-it-off-again) |
| §1, §2 | Reading `nvidia-smi topo -m`; keeping cards on one processor | [Can my computer do it?](#can-my-computer-do-it) |
| §3, §3a, §3b, §3c | Slots, PCIe lanes, switch chips and riser cables | only in the reference |
| §4 | BIOS settings | [Normal PC](#turn-it-on-normal-pc-bare-metal) |
| §4a | Virtual machines in depth | [Proxmox](#turn-it-on-proxmox-virtual-machine) |
| §5 | The driver itself, and the extra options for RTX 50 | [Install the P2P driver](#install-the-p2p-driver) |
| §6 | All measured gains | [Do I need this?](#do-i-need-this) |
| §7 | Checking it, and vLLM's own transfer test | [Check that it really works](#check-that-it-really-works) |
| §7a, §8 | Failures seen for real, and troubleshooting | [Common problems](#common-problems) |
