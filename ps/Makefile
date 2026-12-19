CC      = gcc
CFLAGS  = -O2 -Wall -Wextra -std=c11

all: ps4_benchmark_host

ps4_benchmark_host: ps4_benchmark.c model_weights.h
	$(CC) $(CFLAGS) -o $@ ps4_benchmark.c

# Run on ZedBoard Linux / PetaLinux ARM Cortex-A9:
# arm-linux-gnueabihf-gcc -O2 -Wall -o ps4_benchmark_arm ps4_benchmark.c
clean:
	rm -f ps4_benchmark_host ps4_benchmark_arm
