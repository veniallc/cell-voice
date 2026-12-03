SPU_CC      ?= spu-gcc
SPU_SIZE    ?= spu-size
PPE_CC      ?= gcc
LIBSPE2_INC ?= /usr/include
LIBSPE2_LIB ?= /usr/lib

all: spu/cell_ear_spu.elf cell-ear spu/cell_speak_spu.elf cell-speak

spu/cell_ear_spu.elf: spu/cell_ear_spu.c include/cell_voice_ipc.h
	$(SPU_CC) -O3 -std=c11 -Wall -Wextra spu/cell_ear_spu.c -o $@
	$(SPU_SIZE) $@

cell-ear: ppe/cell_ear.c include/cell_voice_ipc.h
	$(PPE_CC) -O3 -mcpu=cell -maltivec -ffast-math -std=gnu11 -Wall -Wextra \
		-DUSE_CELL_SPE -I$(LIBSPE2_INC) ppe/cell_ear.c \
		-L$(LIBSPE2_LIB) -Wl,-rpath,$(LIBSPE2_LIB) -lspe2 -lpthread -lm -o $@

spu/cell_speak_spu.elf: spu/cell_speak_spu.c include/cell_voice_ipc.h
	$(SPU_CC) -O3 -std=c11 -Wall -Wextra spu/cell_speak_spu.c -o $@
	$(SPU_SIZE) $@

cell-speak: ppe/cell_speak.c include/cell_voice_ipc.h
	$(PPE_CC) -O3 -mcpu=cell -maltivec -ffast-math -std=gnu11 -Wall -Wextra \
		-DUSE_CELL_SPE -I$(LIBSPE2_INC) ppe/cell_speak.c \
		-L$(LIBSPE2_LIB) -Wl,-rpath,$(LIBSPE2_LIB) -lspe2 -lpthread -lm -o $@

host-all: host-ear host-speak

host-ear: ppe/cell_ear.c include/cell_voice_ipc.h
	gcc -O3 -std=gnu11 -Wall -Wextra ppe/cell_ear.c -lm -o cell-ear-host

host-speak: ppe/cell_speak.c include/cell_voice_ipc.h
	gcc -O3 -std=gnu11 -Wall -Wextra ppe/cell_speak.c -lm -o cell-speak-host

convert_whisper: tools/convert_whisper.c
	gcc -O3 -std=c11 -Wall -Wextra tools/convert_whisper.c -lm -o convert_whisper

convert_mmstts: tools/convert_mmstts.c
	gcc -O3 -std=c11 -Wall -Wextra tools/convert_mmstts.c -lm -o convert_mmstts

clean:
	rm -f spu/cell_ear_spu.elf spu/cell_speak_spu.elf cell-ear cell-speak cell-ear-host cell-speak-host convert_whisper convert_mmstts
