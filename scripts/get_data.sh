#!/bin/bash
# downloads the nflverse play-by-play (1999-2025) and participation (2016-2025) files and puts them in HDFS
# usage: bash scripts/get_data.sh [local_dir]

LOCAL=${1:-/tmp/$USER/nfl_data}
URL=https://github.com/nflverse/nflverse-data/releases/download

mkdir -p $LOCAL/pbp $LOCAL/participation

for y in $(seq 1999 2025); do
    f=play_by_play_$y.parquet
    if [ ! -s $LOCAL/pbp/$f ]; then
        echo "downloading $f"
        curl -sfL -o $LOCAL/pbp/$f $URL/pbp/$f || echo "failed: $f"
    fi
done

for y in $(seq 2016 2025); do
    f=pbp_participation_$y.parquet
    if [ ! -s $LOCAL/participation/$f ]; then
        echo "downloading $f"
        curl -sfL -o $LOCAL/participation/$f $URL/pbp_participation/$f || echo "failed: $f"
    fi
done

echo "pbp files: $(ls $LOCAL/pbp | wc -l) (expect 27)"
echo "participation files: $(ls $LOCAL/participation | wc -l) (expect 10)"

hadoop fs -mkdir -p /nfl/pbp /nfl/participation
hadoop fs -put -f $LOCAL/pbp/*.parquet /nfl/pbp/
hadoop fs -put -f $LOCAL/participation/*.parquet /nfl/participation/
hadoop fs -du -s -h /nfl/pbp /nfl/participation
