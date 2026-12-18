#!/bin/bash
# Check progress of batch processing

echo "=========================================="
echo "BATCH PROCESSING PROGRESS CHECK"
echo "=========================================="
echo ""

# Check if process is running
if ps aux | grep -q "08_batch_process_meetings.py" | grep -v grep; then
    echo "✓ Process is RUNNING"
else
    echo "✗ Process is NOT running (may have finished or crashed)"
fi

echo ""
echo "Files created so far:"
echo ""

# Check pyannote features
echo "Features files:"
ls -lh output/pyannote/*_features.csv 2>/dev/null | awk '{print "  " $9 " (" $5 ")"}'

echo ""
echo "Audio clips exported:"
CLIP_COUNT=$(ls output/samples_for_labeling/audio_clips/*.wav 2>/dev/null | wc -l | tr -d ' ')
echo "  $CLIP_COUNT clips"

echo ""
echo "Labeling manifests:"
ls -lh output/samples_for_labeling/labeling_manifest_*.xlsx 2>/dev/null | awk '{print "  " $9 " (" $5 ")"}'

echo ""
echo "=========================================="
echo "To check again, run: bash check_progress.sh"
echo "=========================================="
