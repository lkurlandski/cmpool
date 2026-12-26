# suite.sh ROOT OUT: CPU tests (slow ones too) on 8 cores; the two longest files in parts
cd $1; mkdir -p $2; P=/home/lk3591/Documents/code/ConstantMemoryPooling/.venv/bin/python
for f in dropout distributed operations; do grep -o "^def test_[A-Za-z0-9_]*" tests/test_$f.py | sed "s/def //" | awk -v f=$f '{a[NR%4]=a[NR%4]" tests/test_" f ".py::"$1} END{for(i in a) print a[i]}'; done > $2/jobs
ls -S tests/test_*.py | grep -v "dropout\|distributed\|operations" >> $2/jobs
i=0; while read -r l; do i=$((i+1)); echo "$i $l"; done < $2/jobs | OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONPATH=$1/src taskset -c 0-7 xargs -P 8 -d '\n' -I{} sh -c \
 'set -- {}; n=$1; shift; '$P' -m pytest -q -p no:cacheprovider -m "not gpu" "$@" > '$2'/$n.txt 2>&1; r=$?; [ $r -ne 0 ] && [ $r -ne 5 ] && echo "FAIL $r $n $*"; tail -1 '$2'/$n.txt >> '$2'/sum'
grep -oE "[0-9]+ (passed|failed|error|skipped)" $2/sum | awk '{a[$2]+=$1} END{for(k in a) print a[k], k}'
