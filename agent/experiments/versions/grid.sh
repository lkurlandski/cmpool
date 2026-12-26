# grid.sh PY TORCH CORES N: the CPU suite (slow tests too) in a fresh environment; one line in results.tsv
G=/scratch/$USER/cmpool-grid; E=$G/env-$1-$2; O=$G/out/$1-$2; S=$(dirname "$0")
export UV_CACHE_DIR=$G/cache; rm -rf $E $O; mkdir -p $O
{ uv venv -q --python $1 $E && uv pip install -q --python $E/bin/python --torch-backend cpu "torch==$2.*" numpy pytest hypothesis setuptools; } > $O/install 2>&1 || { printf "$1\t$2\tINSTALL\t$(tail -c 200 $O/install | tr '\n\t' '  ')\n" >> $G/results.tsv; rm -rf $E; exit; }
sed "s#P=/home.*python#P=$E/bin/python#; s/0-7/$3/; s/-P 8/-P $4/" $S/suite.sh > $O/suite.sh
timeout 1500 bash $O/suite.sh $G/src $O/t > $O/res 2>&1
printf "$1\t$($E/bin/python -c 'import torch;print(torch.__version__)' 2>/dev/null || echo $2)\t$(grep -E '^[0-9]+ (passed|failed|error|skipped)' $O/res | tr '\n' ' ')\n" >> $G/results.tsv
rm -rf $E
