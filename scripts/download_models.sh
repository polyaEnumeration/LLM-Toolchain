#!/usr/bin/env bash
set -euo pipefail

MODELS_DIR="models"
mkdir -p "$MODELS_DIR"

TARGET="${1:-15m}"

download_if_missing() {
    local url="$1"
    local out="$2"
    if [ -f "$out" ] && [ -s "$out" ]; then
        echo "[OK] Already present: $out ($(du -h "$out" | cut -f1))"
    else
        echo "[DL] Downloading $out ..."
        curl -fL --progress-bar "$url" -o "$out.tmp"
        mv "$out.tmp" "$out"
        echo "[OK] Downloaded: $out ($(du -h "$out" | cut -f1))"
    fi
}

download_if_missing \
    "https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin" \
    "$MODELS_DIR/tokenizer.bin"

case "$TARGET" in
    15m)
        download_if_missing \
            "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin" \
            "$MODELS_DIR/stories15M.bin"
        ;;
    110m)
        download_if_missing \
            "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories110M.bin" \
            "$MODELS_DIR/stories110M.bin"
        ;;
    all)
        download_if_missing \
            "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin" \
            "$MODELS_DIR/stories15M.bin"
        download_if_missing \
            "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories110M.bin" \
            "$MODELS_DIR/stories110M.bin"
        ;;
    *)
        echo "Usage: $0 [15m|110m|all]"
        exit 1
        ;;
esac

EVAL_FILE="$MODELS_DIR/eval_stories.txt"
if [ ! -f "$EVAL_FILE" ]; then
    cat << 'EOF' > "$EVAL_FILE"
Once upon a time, there was a little girl named Lily. She loved to walk in the park with her brown dog, Max. One sunny morning, Max found a shiny red ball under a big green tree. Lily threw the ball far across the grass, and Max ran fast to catch it. They played all afternoon until the sun went down and it was time to go home for dinner.
One day, a small blue bird sat on the window of Tim's room. The bird sang a sweet song that made Tim smile. He put some bread crumbs outside on the ledge so the bird would have a nice breakfast. Every morning after that, the little blue bird came back to visit Tim and sing again.
Tom had a wooden toy train that he liked to push along the floor. His sister Anna built a tall bridge out of colorful blocks. When Tom pushed the train under the bridge, the blocks wobbled, so they worked together to make the bridge stronger. Both children laughed when the train crossed safely to the other side.
In a quiet forest lived a curious rabbit named Sam. Sam wanted to see what was on the other side of the small stream. He hopped carefully from one smooth stone to the next until he reached a meadow full of yellow flowers. Sam ate a crunchy carrot he had brought and hopped happily back to his cozy burrow.
Sara helped her mom bake a warm apple pie in the kitchen. First, they washed the sweet red apples and cut them into slices. Then Sara stirred the flour and sugar in a big bowl while her mom rolled the dough. When the pie came out of the oven, the whole house smelled wonderful, and the family shared a slice together.
EOF
    echo "[OK] Created eval corpus: $EVAL_FILE"
fi
