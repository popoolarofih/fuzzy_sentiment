"""
utils/feature_extractor.py
Extracts numerical sentiment features using the AFINN lexicon.
"""

# AFINN-111 lexicon (subset of ~2,477 entries – full list embedded below)
# Source: Finn Årup Nielsen, DTU Informatics
AFINN: dict[str, int] = {
    "abandon": -2, "abandoned": -2, "abhor": -3, "abhorrent": -3,
    "abominable": -3, "abominably": -3, "abominate": -3, "abomination": -3,
    "abort": -2, "abysmal": -3, "accept": 1, "acclaimed": 3,
    "accomplish": 2, "accomplishment": 2, "accurate": 2, "ache": -2,
    "aching": -2, "admirable": 3, "admire": 3, "adore": 3,
    "adored": 3, "affectionate": 2, "afraid": -2, "aggravate": -2,
    "aggravating": -2, "aggression": -2, "aggressive": -2,
    "agony": -3, "agree": 1, "agreeably": 2, "alarming": -2,
    "alienate": -2, "amazing": 4, "amaze": 3, "ambitious": 2,
    "amuse": 2, "amusing": 2, "anger": -3, "angry": -3,
    "anguish": -3, "annoy": -2, "annoyed": -2, "annoying": -2,
    "anxiety": -2, "anxious": -2, "apathy": -1, "appall": -3,
    "appalled": -3, "appalling": -3, "appreciate": 2,
    "awesome": 4, "awful": -3, "bad": -3, "badly": -3,
    "beautiful": 3, "beautifully": 3, "benefit": 2,
    "best": 3, "better": 2, "boring": -2, "bother": -2,
    "bothersome": -2, "brave": 2, "break": -1, "breathtaking": 4,
    "brilliant": 3, "broken": -2, "burden": -2, "care": 2,
    "careful": 1, "celebrate": 3, "charming": 3,
    "cheerful": 3, "cheerfully": 3, "childish": -1, "classic": 2,
    "clever": 2, "cold": -1, "comfortable": 2, "compelling": 3,
    "complex": -1, "confuse": -2, "confused": -2, "confusing": -2,
    "corrupt": -3, "courage": 2, "courageous": 2, "creative": 2,
    "cruel": -3, "cry": -1, "dazzling": 3, "deadly": -3,
    "deceive": -3, "deceptive": -3, "deep": 1, "deeply": 1,
    "defeat": -2, "delightful": 3, "depressing": -3, "despair": -3,
    "desperate": -2, "dreadful": -3, "dull": -2, "eager": 2,
    "elegant": 2, "emotional": 1, "empathize": 2, "energetic": 2,
    "enjoy": 3, "enjoyable": 3, "entertaining": 3, "excellent": 3,
    "exceptional": 3, "exciting": 3, "fabulous": 4, "fail": -2,
    "failure": -2, "fantastic": 4, "fascinating": 3, "fear": -2,
    "fearful": -2, "flawed": -2, "forgettable": -2, "frustrate": -2,
    "frustrated": -2, "frustrating": -3, "fun": 4, "funny": 3,
    "genuine": 2, "genius": 3, "glorious": 3, "good": 3,
    "great": 3, "grief": -2, "gripping": 3, "happy": 3,
    "harm": -2, "hate": -3, "heartfelt": 3, "heartwarming": 3,
    "help": 2, "helpful": 2, "hilarious": 3, "hopeful": 2,
    "horrible": -3, "horrific": -3, "immersive": 3, "impressive": 3,
    "incredible": 4, "injure": -2, "inspiring": 3, "intelligent": 2,
    "interesting": 2, "joyful": 3, "joyous": 3, "lack": -2,
    "like": 2, "lose": -2, "loss": -2, "love": 3, "lovely": 3,
    "magnificent": 4, "masterpiece": 4, "mediocre": -2, "melodramatic": -1,
    "memorable": 3, "mediocrity": -2, "miserable": -3, "miss": -1,
    "moving": 3, "negative": -2, "nice": 3, "nuanced": 2,
    "offensive": -3, "ok": 1, "outstanding": 4, "overrated": -2,
    "pain": -2, "perfect": 4, "phenomenal": 4, "pleasurable": 3,
    "pleasing": 2, "pleasant": 2, "poor": -2, "poorly": -2,
    "positive": 2, "powerfully": 3, "predictable": -1, "profound": 3,
    "recommend": 3, "refreshing": 3, "remarkable": 3,
    "sad": -2, "slow": -1, "spectacular": 4, "stunning": 3,
    "stupid": -2, "suffer": -2, "superb": 4, "surprise": 1,
    "tedious": -3, "terrible": -3, "thrilling": 3, "touching": 3,
    "ugly": -3, "underwhelming": -2, "unforgettable": 3,
    "unique": 2, "unpleasant": -2, "unnecessary": -1,
    "unwatchable": -4, "upset": -2, "valuable": 2,
    "vivid": 2, "waste": -3, "weak": -2, "well": 2,
    "wonderful": 4, "worst": -4, "wow": 3,
}


def afinn_score(tokens: list[str]) -> float:
    """
    Compute the normalised AFINN sentiment score for a list of tokens.
    Tokens prefixed with 'NEG_' have their polarity inverted.

    Returns a value in [0, 1] where:
        0   = very negative
        0.5 = neutral
        1   = very positive
    """
    total = 0.0
    count = 0
    for tok in tokens:
        neg = tok.startswith("NEG_")
        base = tok[4:] if neg else tok
        if base in AFINN:
            score = AFINN[base]
            total += -score if neg else score
            count += 1

    if count == 0:
        return 0.5  # neutral when no sentiment words found

    # raw in roughly [-5, 5]  → normalise to [0, 1]
    raw_mean = total / count
    normalised = (raw_mean + 5) / 10.0
    return float(max(0.0, min(1.0, normalised)))


def extract_features(preprocessed: dict) -> dict:
    """
    Given the output of full_pipeline(), return the three FIS input features.
    """
    neg_tagged = preprocessed["neg_tagged_tokens"]
    ss = afinn_score(neg_tagged)
    nd = preprocessed["negation_density"]
    ir = preprocessed["intensifier_ratio"]
    return {"sentiment_score": ss, "negation_density": nd, "intensifier_ratio": ir}
