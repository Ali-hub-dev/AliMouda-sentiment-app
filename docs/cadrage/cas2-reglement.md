# Fiche de cadrage : Questions sur le règlement intérieur

> Remplir chaque rubrique en une à trois phrases. Les rubriques marquées (obligatoire) sont vérifiées par `pytest`.

## Besoin en une phrase (obligatoire)

Répondre en langage courant aux questions des étudiants sur le règlement intérieur, en citant l'article qui fonde la réponse.

## Utilisateur final (obligatoire)

Les étudiants, et le service de scolarité qui reçoit aujourd'hui ces questions répétitives.

## Approche retenue (obligatoire)

Cocher une seule case :

- [ ] Règles métier
- [ ] Machine learning
- [x] RAG
- [ ] Modèle génératif seul

## Justification (obligatoire, citer au moins deux critères de la grille : (a) données étiquetées, (b) vérifiabilité, (c) coût par requête, (d) conséquence d'une erreur)

(b) La réponse doit être vérifiable : l'étudiant doit pouvoir ouvrir l'article cité, ce que permet la recherche dans le document. (a) Il n'existe pas de questions étiquetées, mais le texte du règlement existe déjà. (c) Le volume est faible, quelques dizaines de questions par jour : le coût d'un appel à un modèle de langage reste acceptable.

## Données nécessaires et leur origine (obligatoire)

La version en vigueur du règlement intérieur, fournie par l'administration et découpée par article avec son numéro et sa date. Un jeu de 50 questions rédigées avec la scolarité, chacune avec l'article attendu, sert à l'évaluation.

## Métrique de succès et seuil d'acceptation (obligatoire)

Sur les 50 questions de test : article attendu présent parmi les passages retrouvés dans au moins 90 % des cas, et citation correcte dans au moins 95 % des réponses données. Les questions hors règlement doivent donner lieu à une abstention.

## Conséquence d'une erreur et validation humaine prévue (obligatoire)

Une réponse fausse peut faire manquer un délai ou un recours à un étudiant. L'article est toujours affiché, le système s'abstient s'il ne trouve rien, et la scolarité répond elle-même aux cas de sanction, d'absence ou de recours.

## Risques éthiques ou de confidentialité (obligatoire)

Une question peut révéler une situation personnelle (santé, sanction) : pas de conservation nominative des questions, et mention claire que seule la réponse de l'administration fait foi.

## Approche écartée et pourquoi (facultatif)

Modèle génératif seul : il ne connaît pas ce règlement et pourrait inventer un article plausible, sans source à contrôler.
