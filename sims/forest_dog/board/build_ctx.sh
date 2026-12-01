#!/bin/bash
# build_ctx.sh MODEL_DIR NAME VARIANT [extra quantizer args]
#   MODEL_DIR has NAME.onnx (or NAME_fp32.dlc) and cal_list.txt. VARIANT: w8a8 | w8a16 | fp16 | w8a16_fb (float fallback)
#   -> MODEL_DIR/NAME_VARIANT.dlc and MODEL_DIR/ctx/NAME_VARIANT.bin (HTP v75, soc_model 82 = QCS8275, O3)
set -e
S=$(cd "$(dirname "$0")" && pwd); D=$(cd $1 && pwd); N=$2; V=$3; shift 3; X="$*"
cd $D
[ -f ${N}_fp32.dlc ] || $S/qd.sh "qairt-converter -i $N.onnx --output_path ${N}_fp32.dlc ${CONV_ARGS:-}" > conv_$N.log 2>&1
case $V in
  w8a8)  Q="--act_bitwidth 8 --weights_bitwidth 8 --bias_bitwidth 32 --use_per_channel_quantization --input_list cal_list.txt" ;;
  w8a16) Q="--act_bitwidth 16 --weights_bitwidth 8 --bias_bitwidth 32 --use_per_channel_quantization --input_list cal_list.txt" ;;
  w16a16) Q="--act_bitwidth 16 --weights_bitwidth 16 --bias_bitwidth 32 --input_list cal_list.txt" ;;
  fp16)  Q="--float_bitwidth 16" ;;
  *) Q="$QARGS" ;;
esac
FP16=0; [ $V = fp16 ] && FP16=1
$S/qd.sh "qairt-quantizer -i ${N}_fp32.dlc -o ${N}_$V.dlc $Q --preserve_io_datatype $X" > quant_${N}_$V.log 2>&1 || { tail -20 quant_${N}_$V.log; exit 1; }
mkdir -p ctx
cat > ctx/htp_ext_$V.json <<J
{"graphs": [{"graph_names": ["${GRAPH:-${N}_fp32}"], "vtcm_mb": 8, "O": 3, "fp16_relaxed_precision": $FP16}],
 "devices": [{"dsp_arch": "v75", "soc_model": 82}]}
J
cat > ctx/htp_cfg_$V.json <<J
{"backend_extensions": {"shared_library_path": "/qnn/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so", "config_file_path": "$D/ctx/htp_ext_$V.json"}}
J
$S/qd.sh "qnn-context-binary-generator --backend /qnn/lib/x86_64-linux-clang/libQnnHtp.so --model /qnn/lib/x86_64-linux-clang/libQnnModelDlc.so --dlc_path ${N}_$V.dlc --binary_file ${N}_$V --output_dir ctx --config_file ctx/htp_cfg_$V.json" > ctx/gen_${N}_$V.log 2>&1 || { tail -20 ctx/gen_${N}_$V.log; exit 1; }
ls -la ctx/${N}_$V.bin
