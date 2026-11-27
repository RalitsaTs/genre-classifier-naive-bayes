import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

GENRE_LABELS = {
    "drama": "Драма",
    "sci-fi": "Научна фантастика",
    "history": "История",
    "comedy": "Комедия",
}

DEFAULT_DATA = [
    ("Млад пианист губи слуха си след инцидент и се опитва да възстанови връзката със семейството си.", "drama"),
    ("Сестра и брат се събират в старата къща на баща си, за да разделят наследството и старите си обиди.", "drama"),
    ("Самотна майка се бори за попечителство над детето си и се изправя пред тежък морален избор.", "drama"),
    ("Двама стари приятели се срещат след години раздяла, за да си признаят истината за минала трагедия.", "drama"),
    ("Възрастен учител научава, че има неизлечима болест, и решава да поправи отношенията с учениците си.", "drama"),
    ("Жена напуска провинциалния град, за да започне отначало, но миналото продължава да я преследва.", "drama"),
    ("Космически кораб пресича орбитата на далечна планета, след като екипажът открива странен сигнал.", "sci-fi"),
    ("В бъдеще с квантови импланти хакер попада в забранена мрежа, управлявана от самообучаващ се алгоритъм.", "sci-fi"),
    ("Колония на Марс губи кислородна станция и учен трябва да препрограмира дрон за спасителна мисия.", "sci-fi"),
    ("Пътешественик във времето се озовава в постапокалиптичен свят и търси начин да предотврати срива.", "sci-fi"),
    ("Андроид започва да развива спомени, които не принадлежат на нито един човек в лабораторията.", "sci-fi"),
    ("Изследователска сонда засича изкуствена структура вътре в ледена луна на Сатурн.", "sci-fi"),
    ("През 1878 година млад дипломат участва в сложни преговори в Цариград преди подписването на мирен договор.", "history"),
    ("Хроника за строителството на средновековна крепост и живота на занаятчиите през XIV век.", "history"),
    ("Политически интриги в двора на владетел по време на криза и въстание в провинцията.", "history"),
    ("Дневник на археолог и картограф от XIX век по време на експедиция из Балканите.", "history"),
    ("Съдбата на печатарска работилница в началото на XX век на фона на големи социални промени.", "history"),
    ("Исторически разказ за корабокрушение на търговски галеон в Средиземно море през XVII век.", "history"),
    ("Несръчен стажант по случайност разменя куфарите на двама шефове точно преди важна презентация.", "comedy"),
    ("Съседи водят абсурдна война заради домашен папагал, който повтаря тайните на целия блок.", "comedy"),
    ("Младоженец забравя брачните халки в такси и преживява поредица от нелепи ситуации в деня на сватбата.", "comedy"),
    ("Двама неудачници решават да отворят ресторант за молекулярна кухня без никакъв готварски опит.", "comedy"),
    ("Учител по физкултура се оказва случайно замесен в конкурс за бални танци.", "comedy"),
    ("Семейна екскурзия до морето се превръща в хаос заради счупена навигация и изгубен багаж.", "comedy"),
]


def load_or_create_dataset(csv_path: str = "data.csv") -> pd.DataFrame:
    """Зарежда данните от CSV файл или създава data.csv автоматично при липса."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    full_path = csv_path if os.path.isabs(csv_path) else os.path.join(base_dir, csv_path)

    if not os.path.exists(full_path):
        df = pd.DataFrame(DEFAULT_DATA, columns=["text", "genre"])
        df.to_csv(full_path, index=False, encoding="utf-8")
    else:
        df = pd.read_csv(full_path)

    df = df.dropna(subset=["text", "genre"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["genre"] = df["genre"].astype(str).str.strip().str.lower()
    return df


def train_and_evaluate(df: pd.DataFrame):
    """Обучава Multinomial Naive Bayes класификатора и извежда метрики за оценка."""
    X = df["text"]
    y = df["genre"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB(alpha=1.0)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)

    print("=" * 64)
    print("КЛАСИФИКАТОР НА ЖАНР НА КРАТЪК ТЕКСТ / СИНОПСИС (NAIVE BAYES)")
    print("=" * 64)
    print(f"Общ брой примери: {len(df)} | Обучение: {len(X_train)} | Тест: {len(X_test)}")
    print(f"Точност (Accuracy) върху тестовото множество: {acc:.2%}\n")

    labels_order = ["drama", "sci-fi", "history", "comedy"]
    target_names = [GENRE_LABELS[g] for g in labels_order]

    print("Матрица на объркването (редове = реален жанр, колони = прогноза):")
    cm = confusion_matrix(y_test, y_pred, labels=labels_order)
    cm_df = pd.DataFrame(cm, index=target_names, columns=target_names)
    print(cm_df.to_string())
    print()

    print("Детайлен отчет по класове:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=labels_order,
            target_names=target_names,
            zero_division=0,
        )
    )

    return vectorizer, model


def predict_synopsis(synopsis: str, vectorizer: TfidfVectorizer, model: MultinomialNB):
    """Предсказва жанра на подаден синопсис и показва вероятностите за всеки клас."""
    vec = vectorizer.transform([synopsis])
    pred_genre = model.predict(vec)[0]
    probs = model.predict_proba(vec)[0]

    ranked = sorted(
        zip(model.classes_, probs),
        key=lambda item: item[1],
        reverse=True,
    )

    print(f"\nТекст: \"{synopsis}\"")
    print(f"Прогнозиран жанр: {GENRE_LABELS.get(pred_genre, pred_genre)} ({pred_genre})")
    print("Вероятности по жанрове:")
    for genre, prob in ranked:
        label = GENRE_LABELS.get(genre, genre)
        print(f"  - {label} ({genre}): {prob:.2%}")


def run_demo_samples(vectorizer: TfidfVectorizer, model: MultinomialNB):
    """Тества модела върху четири примерни нови синопсиса."""
    samples = [
        "Екипаж на изследователски кораб попада в черна дупка и открива сигнал от бъдещето.",
        "Млад летописец описва обсадата на града през XV век и тайните споразумения между владетелите.",
        "Разведен счетоводител се опитва да скрие пет котки от хазяина си по време на важна вечеря.",
        "Баща и дъщеря не са си говорили десет години, докато тежка семейна тайна не ги принуждава да се изправят един срещу друг.",
    ]
    print("\n--- Примерни прогнози върху нови синопсиси ---")
    for s in samples:
        predict_synopsis(s, vectorizer, model)


def interactive_loop(vectorizer: TfidfVectorizer, model: MultinomialNB):
    """Интерактивен режим за въвеждане на нови текстове от потребителя."""
    print("\n--- Интерактивен режим (напиши 'изход' за спиране) ---")
    while True:
        try:
            user_text = input("\nВъведи кратък синопсис: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nКрай на програмата.")
            break

        if not user_text:
            print("Моля, въведи непразен текст.")
            continue
        if user_text.lower() in {"изход", "exit", "quit"}:
            print("Довиждане!")
            break

        predict_synopsis(user_text, vectorizer, model)


if __name__ == "__main__":
    dataset = load_or_create_dataset("data.csv")
    vec, clf = train_and_evaluate(dataset)
    run_demo_samples(vec, clf)
    interactive_loop(vec, clf)
