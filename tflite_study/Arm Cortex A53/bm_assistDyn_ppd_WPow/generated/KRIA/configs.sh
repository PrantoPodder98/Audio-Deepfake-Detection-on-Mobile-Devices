declare -a hw_array=(
  "CPU_KRIA" 
  "CPU_KRIA" 
  "CPU_KRIA" 
  "CPU_KRIA" 
  "CPU_KRIA" 
  "CPU_KRIA" 
  "CPU_KRIA" 
  "CPU_KRIA" 
)
declare -a tag_array=(
  "benchmark_model_CPU_KRIA_cpu_1_assist_dynamic_fp32.tflite_1_20_true_"layer.csv"" 
  "benchmark_model_CPU_KRIA_cpu_1_assist_dynamic_fp32.tflite_4_20_true_"layer.csv"" 
  "benchmark_model_CPU_KRIA_cpu_1_assist_dynamic_int8.tflite_1_20_true_"layer.csv"" 
  "benchmark_model_CPU_KRIA_cpu_1_assist_dynamic_int8.tflite_4_20_true_"layer.csv"" 
  "benchmark_model_CPU_KRIA_cpu_1_assist_l_dynamic_fp32.tflite_1_20_true_"layer.csv"" 
  "benchmark_model_CPU_KRIA_cpu_1_assist_l_dynamic_fp32.tflite_4_20_true_"layer.csv"" 
  "benchmark_model_CPU_KRIA_cpu_1_assist_l_dynamic_int8.tflite_1_20_true_"layer.csv"" 
  "benchmark_model_CPU_KRIA_cpu_1_assist_l_dynamic_int8.tflite_4_20_true_"layer.csv"" 
)
declare -a app_array=(
  "benchmark_model" 
  "benchmark_model" 
  "benchmark_model" 
  "benchmark_model" 
  "benchmark_model" 
  "benchmark_model" 
  "benchmark_model" 
  "benchmark_model" 
)
declare -a model_array=(
  "assist_dynamic_fp32.tflite" 
  "assist_dynamic_fp32.tflite" 
  "assist_dynamic_int8.tflite" 
  "assist_dynamic_int8.tflite" 
  "assist_l_dynamic_fp32.tflite" 
  "assist_l_dynamic_fp32.tflite" 
  "assist_l_dynamic_int8.tflite" 
  "assist_l_dynamic_int8.tflite" 
)
declare -a cmd_array=(
  "/home/ubuntu/Workspace/secda_tflite/secda_apps_evaluation_suite/bins/bm_cpu_1  --graph=/home/ubuntu/Workspace/data/otherModels/final_ppd/assist_dynamic_fp32.tflite --num_threads=1 --num_runs=20 --enable_op_profiling=true --profiling_output_csv_file="layer.csv" " 
  "/home/ubuntu/Workspace/secda_tflite/secda_apps_evaluation_suite/bins/bm_cpu_1  --graph=/home/ubuntu/Workspace/data/otherModels/final_ppd/assist_dynamic_fp32.tflite --num_threads=4 --num_runs=20 --enable_op_profiling=true --profiling_output_csv_file="layer.csv" " 
  "/home/ubuntu/Workspace/secda_tflite/secda_apps_evaluation_suite/bins/bm_cpu_1  --graph=/home/ubuntu/Workspace/data/otherModels/final_ppd/assist_dynamic_int8.tflite --num_threads=1 --num_runs=20 --enable_op_profiling=true --profiling_output_csv_file="layer.csv" " 
  "/home/ubuntu/Workspace/secda_tflite/secda_apps_evaluation_suite/bins/bm_cpu_1  --graph=/home/ubuntu/Workspace/data/otherModels/final_ppd/assist_dynamic_int8.tflite --num_threads=4 --num_runs=20 --enable_op_profiling=true --profiling_output_csv_file="layer.csv" " 
  "/home/ubuntu/Workspace/secda_tflite/secda_apps_evaluation_suite/bins/bm_cpu_1  --graph=/home/ubuntu/Workspace/data/otherModels/final_ppd/assist_l_dynamic_fp32.tflite --num_threads=1 --num_runs=20 --enable_op_profiling=true --profiling_output_csv_file="layer.csv" " 
  "/home/ubuntu/Workspace/secda_tflite/secda_apps_evaluation_suite/bins/bm_cpu_1  --graph=/home/ubuntu/Workspace/data/otherModels/final_ppd/assist_l_dynamic_fp32.tflite --num_threads=4 --num_runs=20 --enable_op_profiling=true --profiling_output_csv_file="layer.csv" " 
  "/home/ubuntu/Workspace/secda_tflite/secda_apps_evaluation_suite/bins/bm_cpu_1  --graph=/home/ubuntu/Workspace/data/otherModels/final_ppd/assist_l_dynamic_int8.tflite --num_threads=1 --num_runs=20 --enable_op_profiling=true --profiling_output_csv_file="layer.csv" " 
  "/home/ubuntu/Workspace/secda_tflite/secda_apps_evaluation_suite/bins/bm_cpu_1  --graph=/home/ubuntu/Workspace/data/otherModels/final_ppd/assist_l_dynamic_int8.tflite --num_threads=4 --num_runs=20 --enable_op_profiling=true --profiling_output_csv_file="layer.csv" " 
)
declare -a del_array=(
  "cpu" 
  "cpu" 
  "cpu" 
  "cpu" 
  "cpu" 
  "cpu" 
  "cpu" 
  "cpu" 
)
declare -a del_version_array=(
  "1" 
  "1" 
  "1" 
  "1" 
  "1" 
  "1" 
  "1" 
  "1" 
)
declare -a version_array=(
  "1_0" 
  "1_0" 
  "1_0" 
  "1_0" 
  "1_0" 
  "1_0" 
  "1_0" 
  "1_0" 
)
