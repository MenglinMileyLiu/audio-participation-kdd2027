#!/bin/bash
# Process one meeting at a time using existing scripts

MEETING_FILE="$1"
TARGET_SAMPLES="${2:-50}"

if [ -z "$MEETING_FILE" ]; then
    echo "Usage: bash process_meeting_simple.sh 'Meeting Name.mp3' [target_samples]"
    exit 1
fi

echo "=========================================="
echo "Processing: $MEETING_FILE"
echo "Target samples: $TARGET_SAMPLES"
echo "=========================================="

# This will use your existing working scripts
# Just run them manually one at a time

echo ""
echo "To process this meeting, run these commands:"
echo ""
echo "1. Edit 01_audio_diarization_starter.py to set:"
echo "   audio_file = '$MEETING_FILE'"
echo ""
echo "2. Run diarization:"
echo "   python 01_audio_diarization_starter.py"
echo ""
echo "3. Edit 04_weighted_sampling.py to set the meeting name"
echo ""
echo "4. Run sampling:"
echo "   python 04_weighted_sampling.py"
echo ""
echo "This approach works because each script completes and frees memory before the next one runs."

