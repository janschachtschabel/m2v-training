import pandas as pd

from m2vtrain.corpus import build_pairs, build_tokenlearn_pool, document_text, training_texts


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "title": ["Brüche", "Licht", "Ohne"],
            "description": ["Brüche addieren", "Licht und Pflanze", ""],
            "keywords": [["Bruch", "Mathe"], [], ["Satz"]],
        }
    )


def test_document_text_with_and_without_keywords():
    row = _frame().iloc[0]
    assert document_text(row, with_keywords=False) == "Brüche. Brüche addieren"
    assert document_text(row, with_keywords=True) == "Brüche. Brüche addieren. Bruch, Mathe"
    assert document_text(_frame().iloc[2], with_keywords=False) == "Ohne"


def test_document_text_does_not_double_punctuation():
    row = {"title": "Was ist Licht?", "description": "Eine Erklärung", "keywords": []}
    assert document_text(row, with_keywords=False) == "Was ist Licht? Eine Erklärung"


def test_training_texts_includes_keywords_and_samples_deterministically():
    df = _frame()
    assert training_texts(df, max_texts=None, seed=0)[0] == "Brüche. Brüche addieren. Bruch, Mathe"
    sampled = training_texts(df, max_texts=2, seed=0)
    assert len(sampled) == 2
    assert sampled == training_texts(df, max_texts=2, seed=0)


def test_build_pairs_keyword_to_document_and_title_to_description():
    anchors, positives = build_pairs(_frame(), max_pairs=None, seed=0)
    pairs = set(zip(anchors, positives))

    assert ("Bruch", "Brüche. Brüche addieren") in pairs
    assert ("Mathe", "Brüche. Brüche addieren") in pairs
    assert ("Licht", "Licht und Pflanze") in pairs  # title -> description
    assert ("Satz", "Ohne") in pairs
    assert all(positive for positive in positives)


def test_build_pairs_respects_cap():
    anchors, positives = build_pairs(_frame(), max_pairs=2, seed=0)
    assert len(anchors) == len(positives) == 2


def test_tokenlearn_pool_without_extras_equals_training_texts():
    from m2vtrain.corpus import build_tokenlearn_pool

    df = _frame()
    for limit in (None, 2):
        pool = build_tokenlearn_pool(df, limit, seed=3)
        assert pool.teacher_texts == training_texts(df, limit, seed=3)  # cached teacher embeddings stay valid
        assert all(example.transform for example in pool.examples)


def test_tokenlearn_pool_adds_fulltext_questions_and_keyword_variants():
    from m2vtrain.corpus import build_tokenlearn_pool

    df = _frame().assign(
        fulltext=["Erster Absatz.\nZweiter Absatz.", "", ""],
        questions=[["Was ist ein Bruch?"], [], []],
        answers=[[], [], []],
    )
    pool = build_tokenlearn_pool(df, None, seed=0, chunk_chars=200, keyword_terms=["Brüche"])

    assert "Erster Absatz. Zweiter Absatz." in pool.teacher_texts
    assert "Was ist ein Bruch?" in pool.teacher_texts
    keyword = [example for example in pool.examples if example.document is None]
    assert {example.text for example in keyword} == {"Brüche", "brüche", "Bruch"}
    assert len({example.teacher_index for example in keyword}) == 1  # all variants learn the same target
    assert not any(example.transform for example in keyword)
    # the documents of one fold and every keyword example
    selected = pool.select({0})
    assert {example.document for example in selected} == {0, None}

    without_questions = build_tokenlearn_pool(df, None, seed=0, questions=False)
    assert "Was ist ein Bruch?" not in without_questions.teacher_texts


def test_tokenlearn_pool_adds_metadata_text():
    from m2vtrain.corpus import build_tokenlearn_pool

    df = _frame().assign(metadata=["Fach: Mathematik. Thema: Brüche", "", ""])
    pool = build_tokenlearn_pool(df, None, seed=0, metadata=True)
    assert "Fach: Mathematik. Thema: Brüche" in pool.teacher_texts
    assert "Fach: Mathematik. Thema: Brüche" not in build_tokenlearn_pool(df, None, seed=0).teacher_texts


def test_build_pairs_adds_question_answer_pairs():
    df = _frame().assign(
        questions=[["Wie addiert man Brüche?"], [], []],
        answers=[["Indem man die Nenner gleich macht."], [], []],
    )
    anchors, positives = build_pairs(df, max_pairs=None, seed=0, answers=True)
    assert ("Wie addiert man Brüche?", "Indem man die Nenner gleich macht.") in set(zip(anchors, positives))
    assert "Indem man die Nenner gleich macht." not in build_pairs(df, max_pairs=None, seed=0)[1]


def test_build_pairs_adds_question_pairs():
    df = _frame().assign(questions=[["Wie addiert man Brüche?"], [], []])
    anchors, positives = build_pairs(df, max_pairs=None, seed=0)
    assert ("Wie addiert man Brüche?", "Brüche. Brüche addieren") in set(zip(anchors, positives))
    anchors, _ = build_pairs(df, max_pairs=None, seed=0, questions=False)
    assert "Wie addiert man Brüche?" not in anchors


def test_keyword_list_pairs_link_terms_to_mentioning_documents():
    from m2vtrain.corpus import keyword_list_pairs

    df = _frame().assign(fulltext=["", "Die Photosynthese braucht Licht.", ""])
    anchors, positives = keyword_list_pairs(df, ["Photosynthese", "Zelle"], max_docs_per_keyword=2, seed=0)
    assert list(zip(anchors, positives)) == [("Photosynthese", "Licht. Licht und Pflanze")]


def _extended_frame():
    return pd.DataFrame(
        {
            "title": ["Bruch im Betrieb", "Licht im Labor", "Pflanze im Garten"],
            "description": ["Brüche anwenden.", "Licht messen.", "Pflanzen pflegen."],
            "keywords": [["Bruch"], ["Licht"], []],
            "questions": [["Was ist ein Bruch?"], [], []],
            "answers": [[], [], []],
            "search_queries": [["bruch betrieb"], ["licht labor"], []],
            "objectives": [["Brüche anwenden können"], [], []],
            "entities": [["Pythagoras", "Bruch"], ["Pythagoras"], ["Pflanze"]],
            "entity_forms": [[("Pythagoras", "Pythagoras'")], [], []],
            "metadata": ["Fach: Mathematik", "Fach: Physik", ""],
        },
        index=[10, 11, 12],
    )


def test_entity_terms_count_documents_and_keep_first_document_and_forms():
    from m2vtrain.corpus import entity_terms

    terms = entity_terms(_extended_frame(), min_docs=1)
    assert [term.name for term in terms] == ["Pythagoras", "Bruch", "Pflanze"]
    assert terms[0].documents == 2 and terms[0].document == 10 and terms[0].forms == ("Pythagoras'",)
    assert [term.name for term in entity_terms(_extended_frame(), min_docs=2)] == ["Pythagoras"]
    assert len(entity_terms(_extended_frame(), max_terms=1)) == 1


def test_pool_adds_search_queries_objectives_entities_and_extra_texts():
    from m2vtrain.corpus import entity_terms

    df = _extended_frame()
    pool = build_tokenlearn_pool(
        df, None, 0, questions=False, search_queries=True, keyword_terms=["Bruch"],
        entities=entity_terms(df), extra_texts=["Ein Lexikonartikel."],
    )
    texts = pool.teacher_texts
    assert "bruch betrieb" in texts and "Brüche anwenden können" in texts and "Was ist ein Bruch?" not in texts
    assert texts.count("Bruch") == 1  # the entity is already a keyword term
    pythagoras = [e for e in pool.examples if pool.teacher_texts[e.teacher_index] == "Pythagoras"]
    assert {e.text for e in pythagoras} >= {"Pythagoras", "pythagoras", "Pythagoras'"}
    assert all(e.document == 10 and not e.transform for e in pythagoras)
    extra = [e for e in pool.examples if e.text == "Ein Lexikonartikel."]
    assert extra[0].document is None and extra[0].transform
    assert len(pool.select({12})) < len(pool.examples)


def test_pool_cap_keeps_every_document_text_first():
    df = _extended_frame()
    pool = build_tokenlearn_pool(df, 4, 0, search_queries=True)
    documents = {document_text(row, with_keywords=True) for _, row in df.iterrows()}
    assert len(pool.teacher_texts) == 4 and documents <= set(pool.teacher_texts)


def test_build_pairs_adds_queries_objectives_entities_and_metadata():
    anchors, positives = build_pairs(
        _extended_frame(), None, 0, questions=False, search_queries=True, entities=True, metadata=True
    )
    pairs = set(zip(anchors, positives))
    assert ("bruch betrieb", "Bruch im Betrieb. Brüche anwenden.") in pairs
    assert ("Brüche anwenden können", "Bruch im Betrieb. Brüche anwenden.") in pairs
    assert ("Pythagoras", "Licht im Labor. Licht messen.") in pairs
    assert ("Fach: Physik", "Licht im Labor. Licht messen.") in pairs
    assert not any(anchor == "Was ist ein Bruch?" for anchor in anchors)
