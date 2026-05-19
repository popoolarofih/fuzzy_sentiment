"""
utils/preprocessor.py
NLP preprocessing pipeline — zero external downloads required.
"""
import re, string

# Built-in stopwords (NLTK-compatible), preserving negation words
_RAW_STOP = {
    "i","me","my","myself","we","our","ours","ourselves","you","your","yours",
    "yourself","yourselves","he","him","his","himself","she","her","hers",
    "herself","it","its","itself","they","them","their","theirs","themselves",
    "what","which","who","whom","this","that","these","those","am","is","are",
    "was","were","be","been","being","have","has","had","having","do","does",
    "did","doing","a","an","the","and","but","if","or","because","as","until",
    "while","of","at","by","for","with","about","against","between","into",
    "through","during","before","after","above","below","to","from","up","down",
    "in","out","on","off","over","under","again","further","then","once","here",
    "there","when","where","why","how","all","both","each","few","more","most",
    "other","some","such","own","same","than","too","very","s","t","can","will",
    "just","don","should","now","d","ll","m","o","re","ve","y","ain","ma",
    "so","any","only","also","way","new","old","much","many","make","first",
    "last","long","come","right","go","seem","mr","mrs","could","would",
    "might","must","let","say","think","know","see","look","want","give","use",
    "find","tell","ask","work","feel","try","leave","call","keep","put","set",
    "run","move","live","hold","turn","upon","across","however","although",
    "though","since","whereas","whatever","whenever","wherever","whether",
    "throughout","therefore","thus","hence","moreover","furthermore","indeed",
    "meanwhile","already","yet","also","else","otherwise",
}
_NEGATION_PRESERVE = {
    "not","no","never","nor","neither","without","cant","dont","doesnt",
    "didnt","isnt","arent","wasnt","werent","wont","wouldnt","shouldnt",
    "couldnt","hadnt","hasnt","havent","cannot",
}
_STOP = _RAW_STOP - _NEGATION_PRESERVE

NEGATION_CUES = _NEGATION_PRESERVE
INTENSIFIERS = {
    "very","extremely","incredibly","absolutely","utterly","completely",
    "totally","highly","remarkably","exceedingly","tremendously","awfully",
    "terribly","insanely","super","perfectly","deeply","truly","strongly",
    "greatly","hugely",
}
DOWNTONERS = {
    "somewhat","fairly","rather","quite","slightly","barely","hardly",
    "scarcely","almost","nearly","partially","mildly","moderately",
    "pretty","relatively",
}

_SUFFIX_RULES = [
    (r"ies$","y"), (r"ied$","y"), (r"es$",""), (r"ed$",""),
    (r"ing$",""), (r"s$",""), (r"ly$",""), (r"ness$",""),
    (r"ment$",""), (r"ful$",""), (r"less$",""), (r"ous$",""),
]

def _lemmatize(w):
    if len(w) <= 3: return w
    for pat, rep in _SUFFIX_RULES:
        if re.search(pat, w):
            s = re.sub(pat, rep, w)
            if len(s) >= 3: return s
            return w
    return w

def clean_text(text):
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()

def _tokenize(text):
    text = text.replace("'", "")
    return [t for t in re.split(r"\s+", text) if t]

def apply_negation_tagging(tokens, window=3):
    tagged = list(tokens)
    neg_countdown = 0
    for i, tok in enumerate(tokens):
        base = tok[4:] if tok.startswith("neg_") else tok
        if base in NEGATION_CUES:
            neg_countdown = window
        elif neg_countdown > 0:
            tagged[i] = "NEG_" + tok
            neg_countdown -= 1
        if tok in {"but","however","although"}:
            neg_countdown = 0
    return tagged

def tokenize_and_lemmatize(text):
    tokens = _tokenize(text)
    tokens = [t for t in tokens if t not in string.punctuation]
    tokens = [t for t in tokens if t not in _STOP and len(t) > 1]
    return [_lemmatize(t) for t in tokens]

def full_pipeline(text):
    cleaned    = clean_text(text)
    tokens     = tokenize_and_lemmatize(cleaned)
    neg_tagged = apply_negation_tagging(tokens)
    n_neg = sum(1 for t in neg_tagged if t.startswith("NEG_"))
    n_int = sum(1 for t in tokens if t in INTENSIFIERS or t in DOWNTONERS)
    n_all = max(len(tokens), 1)
    return {
        "clean_text":        cleaned,
        "tokens":            tokens,
        "neg_tagged_tokens": neg_tagged,
        "negation_density":  round(min(n_neg / n_all, 1.0), 4),
        "intensifier_ratio": round(min(n_int / n_all, 1.0), 4),
    }
