# Constraints (`constraints/`)

Do **not** invent or copy unverified ZedBoard pin assignments from memory.

Download the official Digilent ZedBoard Master XDC (`ZedBoard-Master.xdc` for `xc7z020clg484-1`) from Digilent's official `digilent-xdc` GitHub repository or Vivado board files before assigning pins for:

- `100 MHz` PL clock (`GCLK`)
- `8` onboard LEDs (`LD0`–`LD7`)
- `8` slide switches (`SW0`–`SW7`)
- `5` pushbuttons (`BTNC`, `BTND`, `BTNL`, `BTNR`, `BTNU`)

Keep PS DDR3, SD card, and USB-UART (`J14`) configured through the Zynq-7000 PS7 Processing System preset for ZedBoard in Vivado IP Integrator.
