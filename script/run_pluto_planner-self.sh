# 基础参数
PLANNER="pluto_planner"
CHALLENGE="nuplan_challenge"
CKPT="lastGNN12wan5wcil-64.ckpt"
OUT_BASE="/home/ly/lastGNN12wan5wcil-64-R"

START=1
END=5

# 循环执行
for i in $(seq $START $END); do
    BATCH_NAME="test14-hard-batch${i}"
    OUT_DIR="${OUT_BASE}"

    echo ">>> 开始执行批次: $BATCH_NAME"
    sleep 5
    echo ">>> 执行命令: sh ../script/run_pluto_planner.sh"

    sh ./script/run_pluto_planner.sh $PLANNER $CHALLENGE $BATCH_NAME $CKPT $OUT_DIR

    echo ">>> 批次 $BATCH_NAME 完成，等待 60 秒..."
    sleep 60

    echo ">>> 完成60秒等待..."

done

echo ">>> 所有批次执行完毕！"

# sh script/run_pluto_planner-self.sh