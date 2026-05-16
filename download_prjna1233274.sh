#!/bin/bash
set -euo pipefail

PROJECT_DIR="/beegfs/home/e.sharaborin/bio/GeneMutation2Transcriptome"
RAW_DIR="$PROJECT_DIR/data/raw_fastq"
SRA_DIR="$PROJECT_DIR/data/sra"

mkdir -p "$RAW_DIR" "$SRA_DIR"

cd "$PROJECT_DIR"

cat > samples.tsv <<EOF
sample_id	condition	donor	run1	run2
donor1_TE	TE	donor1	SRR32612525	SRR32612526
donor1_Cas9	Cas9	donor1	SRR32612519	SRR32612520
donor2_TE	TE	donor2	SRR32612517	SRR32612518
donor2_Cas9	Cas9	donor2	SRR32612511	SRR32612512
donor3_TE	TE	donor3	SRR32612509	SRR32612510
donor3_Cas9	Cas9	donor3	SRR32612503	SRR32612504
EOF

tail -n +2 samples.tsv | while IFS=$'\t' read -r sample_id condition donor run1 run2
do
    echo "=============================="
    echo "Processing $sample_id"
    echo "Runs: $run1 $run2"
    echo "=============================="

    mkdir -p "$RAW_DIR/$sample_id"

    for run in "$run1" "$run2"
    do
        echo "Downloading $run..."
        prefetch "$run" --output-directory "$SRA_DIR"

        echo "Converting $run to FASTQ..."
        fasterq-dump "$run" \
            --split-files \
            --threads 8 \
            --outdir "$RAW_DIR/$sample_id" \
            --temp "$PROJECT_DIR/tmp"
    done

    echo "Compressing FASTQ..."
    gzip "$RAW_DIR/$sample_id"/*.fastq

    echo "Merging technical runs for $sample_id..."

    cat "$RAW_DIR/$sample_id/${run1}_1.fastq.gz" "$RAW_DIR/$sample_id/${run2}_1.fastq.gz" \
        > "$RAW_DIR/$sample_id/${sample_id}_R1.fastq.gz"

    cat "$RAW_DIR/$sample_id/${run1}_2.fastq.gz" "$RAW_DIR/$sample_id/${run2}_2.fastq.gz" \
        > "$RAW_DIR/$sample_id/${sample_id}_R2.fastq.gz"

    echo "Done $sample_id"
done

echo "All downloads completed."