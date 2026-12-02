#!/bin/bash
# build.sh: optrace builds of the five NPU contexts in $VQ_OPT. The four perception networks reuse the board DLCs
# ($VQ_DATA/models); the diffusion policy is rebuilt as fp16 from $VQ_DLM/dlm.onnx. Each context is generated with
# detailed optrace profiling (which also writes its schematic), and a stage dir holds each context with one input.
set -e
H=$(cd "$(dirname "$0")" && pwd); QD=$H/../../board/qd.sh
: ${VQ_DATA:?} ${VQ_OPT:?} ${VQ_OPT_REMOTE:?} ${VQ_DLM:?}
M=$VQ_DATA/models; O=$VQ_OPT; D=$VQ_OPT_REMOTE; mkdir -p $O; cd $O
cp $M/clip/clip_w8a16.dlc clip.dlc; cp $M/da2/da2_fp16.dlc da2.dlc; cp $M/vipl/vipl_w8a8h1.25mix.dlc vipl.dlc
cp $M/yolo/yolo_w8a8.dlc yolo.dlc; cp $VQ_DLM/dlm.onnx dlm.onnx
export VQ_DATA=$O                       # qd.sh mounts $VQ_DATA
$QD "qairt-converter -i $O/dlm.onnx --output_path $O/dlm_fp32.dlc" > conv_dlm.log 2>&1
$QD "qairt-quantizer -i $O/dlm_fp32.dlc -o $O/dlm.dlc --float_bitwidth 16 --preserve_io_datatype" > quant_dlm.log 2>&1
declare -A G=([clip]=clip_fp32 [da2]=da2_fp32 [vipl]=vipl_ovr_w8a8h1_25mix [yolo]=yolo_fp32 [dlm]=dlm_fp32)
declare -A F=([clip]=0 [da2]=1 [vipl]=0 [yolo]=0 [dlm]=1)
for m in clip da2 vipl yolo dlm; do
  echo "{\"graphs\": [{\"graph_names\": [\"${G[$m]}\"], \"vtcm_mb\": 8, \"O\": 3, \"fp16_relaxed_precision\": ${F[$m]}}], \"devices\": [{\"dsp_arch\": \"v75\", \"soc_model\": 82}]}" > ext_$m.json
  echo "{\"backend_extensions\": {\"shared_library_path\": \"/qnn/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so\", \"config_file_path\": \"$O/ext_$m.json\"}}" > cfg_$m.json
  mkdir -p ctx_$m; ( cd ctx_$m && $QD "qnn-context-binary-generator --backend /qnn/lib/x86_64-linux-clang/libQnnHtp.so --model /qnn/lib/x86_64-linux-clang/libQnnModelDlc.so --dlc_path $O/$m.dlc --binary_file $m --output_dir $O/ctx_$m --config_file $O/cfg_$m.json --profiling_level detailed --profiling_option optrace" > $O/gen_$m.log 2>&1 ) &
done; wait
S=$O/stage; rm -rf $S; mkdir -p $S
for m in clip da2 vipl yolo; do
  mkdir -p $S/$m; cp ctx_$m/$m.bin $M/$m/in/eval00/*.raw $S/$m/
  L=$(head -1 $M/$m/eval_list.txt | sed "s#$M/$m/in/eval00#$D/$m#g"); printf "%s\n%s\n%s\n" "$L" "$L" "$L" > $S/$m/input_list.txt
done
mkdir -p $S/dlm; cp ctx_dlm/dlm.bin $VQ_DLM/in/lat/*.raw $S/dlm/
L="x:=$D/dlm/x.raw temb:=$D/dlm/temb.raw cond:=$D/dlm/cond.raw"; printf "%s\n%s\n%s\n" "$L" "$L" "$L" > $S/dlm/input_list.txt
chmod -R a+rX $O; chmod a+rwx $O; ls -la ctx_*/*.bin
