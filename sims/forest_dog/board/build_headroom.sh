#!/bin/bash
# build_headroom.sh MODEL_DIR NAME ACT_BW FACTOR : calibrate on cal_list.txt (w8 per-channel, aACT_BW), widen every activation
# range by FACTOR (headroom.py), re-convert with the overrides and quantize -> ctx/NAME_w8a<BW>h<F>.bin
set -e
S=$(cd "$(dirname "$0")" && pwd); D=$(cd $1 && pwd); N=$2; B=$3; F=$4; V=w8a${B}h${F}${VSUF:-}; cd $D
$S/qd.sh "qairt-quantizer -i ${N}_fp32.dlc -o enc_a$B.dlc --act_bitwidth $B --use_per_channel_quantization --input_list cal_list.txt --preserve_io_datatype --dump_encoding_json" > enc_a$B.log 2>&1
$S/qd.sh "SYM16=${SYM16:-} MIX16='${MIX16:-}' MIXF=${MIXF:-1.5} python3 $S/headroom.py enc_a${B}_encoding.json ovr_$V.json $F"
$S/qd.sh "qairt-converter -i $N.onnx --output_path ${N}_ovr_$V.dlc --quantization_overrides ovr_$V.json --preserve_io_datatype" > conv_ovr_$V.log 2>&1
# build_ctx.sh quantizes NAME_fp32.dlc: point it at the override dlc via a temp name
mkdir -p .ovr_$V; ln -sf ../${N}_ovr_$V.dlc .ovr_$V/${N}_fp32.dlc; ln -sf ../cal_list.txt .ovr_$V/cal_list.txt
QARGS="--act_bitwidth $B --weights_bitwidth 8 --bias_bitwidth 32 --use_per_channel_quantization --input_list cal_list.txt" GRAPH=${GRAPH:-${N}_ovr_$V} $S/build_ctx.sh $D/.ovr_$V $N $V
mkdir -p ctx; mv .ovr_$V/ctx/${N}_$V.bin ctx/; cp .ovr_$V/${N}_$V.dlc .
