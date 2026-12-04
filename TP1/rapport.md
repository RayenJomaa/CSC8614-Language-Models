# CSC8614
## TP1

## Exercice 1

### 1.a. Organisation du dépôt

Le dossier TP1 contient quatre scripts Python correspondant
aux différents exercices du TP :

- ex1_tokenizer.py : tokenisation BPE.
- ex2_positions.py : encodages positionnels et PCA.
- ex3_probs.py : probabilités et perplexité.
- ex4_generation.py : méthodes de génération.
- requirements.txt : dépendances.
- img/ : les captures d'écran.
- rapport.md : rapport du TP.

### 1.b. Environnement expérimental

Les expériences sont réalisées sur le cluster Arcadia
de l'école avec Slurm.


#### Configuration logicielle

| Composant | Version |
|---|---|
| OS | Linux x86_64 |
| Python | 3.10.22 |
| PyTorch | 2.6.0+cu124 |
| Transformers | 4.51.3 |
| Plotly | 6.0.1 |
| Scikit-learn | 1.6.1 |
| NumPy | 1.26.4 |
| Pandas | 2.2.3 |

#### Configuration matérielle initiale

| Paramètre | Valeur |
|---|---|
| Cluster | Arcadia |
| Partition Slurm | gpu |
| Compte | csc_8614 |
| GPU | NVIDIA L4 |
| Mémoire GPU accessible | 22.04 GiB |
| Pilote NVIDIA | 595.84 |
| CUDA PyTorch | 12.4 |
| CUDA disponible | True |

#### Reproductibilité

Le seed de référence est fixé à 42.
Les expériences de sampling utiliseront également
plusieurs seeds contrôlés.

## Exercice 2

### 2.a. Tokenisation d'une phrase

Phrase étudiée :

> Artificial intelligence is metamorphosing the world!

Résultat de l'exécution :

```text
Tokens: ['Art', 'ificial', 'Ġintelligence', 'Ġis', 'Ġmet', 'amorph', 'osing', 'Ġthe', 'Ġworld', '!']
Number of tokens: 10
Vocabulary size: 50257
```

Le symbole Ġ représente un espace précédant le fragment
de texte dans la représentation interne du tokenizer GPT-2.
Il permet de conserver l'information relative aux espaces
lors de la tokenisation et de reconstruire le texte original
lors du décodage. Il ne constitue pas un token spécial
indépendant comme un token de fin de séquence.

![Exécution de la tokenisation GPT-2](img/tokenizer_2a.png)


### 2.b. Identifiants des tokens

Les identifiants obtenus après encodage sont :

```text
[8001, 9542, 4430, 318, 1138, 37670, 2752, 262, 995, 0]
```

| Token | ID | Décodage | Remarque |
|---|---:|---|---|
| Art | 8001 | 'Art' | Début du mot |
| ificial | 9542 | 'ificial' | Suite du mot |
| Ġintelligence | 4430 | ' intelligence' | Espace initial |
| Ġis | 318 | ' is' | Espace initial |
| Ġmet | 1138 | ' met' | Début du mot avec espace |
| amorph | 37670 | 'amorph' | Fragment intermédiaire |
| osing | 2752 | 'osing' | Fin du mot |
| Ġthe | 262 | ' the' | Article avec espace |
| Ġworld | 995 | ' world' | Mot avec espace |
| ! | 0 | '!' | Ponctuation |

Un token est une unité textuelle issue de la tokenisation.
Un token ID est l'identifiant entier associé à cette unité
dans le vocabulaire du modèle. Cet identifiant permet
notamment de retrouver son vecteur d'embedding.

Le décodage de l'ensemble des identifiants permet de
reconstruire exactement la phrase originale.

```text
Reconstruction successful: True
```


### 2.c. Observations sur la tokenisation BPE

- Les mots fréquents comme intelligence, is, the et world
  sont représentés par un seul token dans cette phrase.

- Le mot Artificial est décomposé en deux fragments :
  Art et ificial.

- Le mot metamorphosing est décomposé en trois fragments :
  Ġmet, amorph et osing. Le BPE permet ainsi de représenter
  des mots complexes en réutilisant des sous-mots connus.

- Le point d'exclamation est traité comme un token
  indépendant, dont l'identifiant est 0.

- Les espaces sont conservés grâce au préfixe Ġ.
  Ils participent donc à la représentation du texte.

Ces observations illustrent le principe du BPE, qui repose
sur la fusion de fragments fréquents dans le corpus
d'apprentissage. Cette approche constitue un compromis
entre une tokenisation par caractère et par mot, tout en
limitant la taille du vocabulaire.


### 2.d. Tokenisation des mots rares

Phrase étudiée :

> GPT models use BPE tokenization to process unusual words like antidisestablishmentarianism.

Résultats :

```text
Tokens: ['G', 'PT', 'Ġmodels', 'Ġuse', 'ĠB', 'PE', 'Ġtoken',
'ization', 'Ġto', 'Ġprocess', 'Ġunusual', 'Ġwords', 'Ġlike',
'Ġant', 'idis', 'establishment', 'arian', 'ism', '.']

Number of tokens: 19

Sub-tokens: ['Ġant', 'idis', 'establishment', 'arian', 'ism']
Number of sub-tokens: 5
Reconstruction successful: True
```

| Sous-token | ID |
|---|---:|
| Ġant | 1885 |
| idis | 29207 |
| establishment | 44390 |
| arian | 3699 |
| ism | 1042 |

Le mot antidisestablishmentarianism est décomposé en cinq
sous-tokens. Le BPE permet de représenter ce mot rare sans
avoir besoin de l'inclure entièrement dans le vocabulaire.
Il réutilise des fragments appris pendant la construction
du tokenizer, comme establishment et ism.

Cette approche permet de limiter la taille du vocabulaire
tout en conservant la capacité de représenter des mots
rares ou inconnus. Le décodage reconstruit correctement
le mot original.


## Exercice 3 

### 3.a. Extraction des encodages positionnels

Résultats de l'exécution :

```text
Model: gpt2
Shape position embeddings: torch.Size([1024, 768])
n_embd: 768
n_positions: 1024
Vocabulary size: 50257
Number of layers: 12
Number of attention heads: 12
Position embedding parameters: 786432
Device: cpu
```

La matrice des encodages positionnels possède 1024 lignes
et 768 colonnes. Chaque ligne représente une position
dans la séquence et chaque colonne correspond à une
composante du vecteur associé à cette position.

Ces vecteurs sont appris pendant le pré-entraînement
du modèle. Ils sont ajoutés aux embeddings des tokens
afin d'intégrer l'information relative à leur position.

Le paramètre n_positions indique la longueur maximale
du contexte de GPT-2, soit 1024 tokens. Dans une génération
autorégressive standard, le prompt et les nouveaux tokens
doivent respecter cette limite.

La matrice contient 1024 × 768 = 786432 paramètres appris.

L'extraction est réalisée sur CPU car cette opération
ne nécessite pas de calcul intensif.


### 3.b. Visualisation des 50 premières positions

Une PCA est appliquée aux 50 premiers vecteurs
positionnels afin de réduire leur dimension de 768 à 2.

Résultats :

| Indicateur | Valeur |
|---|---:|
| Dimension initiale | (50, 768) |
| Dimension après PCA | (50, 2) |
| Variance expliquée PCA 1 | 51.2715 % |
| Variance expliquée PCA 2 | 34.0806 % |
| Variance totale expliquée | 85.3520 % |

![PCA des 50 premières positions](img/positions_50.png)

[Visualisation interactive](positions_50.html)

La position 0 est nettement isolée du reste des points.
Les positions 1 à 49 suivent une trajectoire courbe
et relativement continue. Les positions consécutives
sont généralement proches dans l'espace projeté.
Les dernières positions apparaissent plus rapprochées.

La position 0 pourrait posséder une représentation
particulière liée au début du contexte.

La PCA permet de visualiser en deux dimensions des
vecteurs initialement composés de 768 valeurs.
Les deux premières composantes conservent environ
85.35 % de la variance des données étudiées.

### 3.c. Visualisation des 200 premières positions

Résultats :

| Indicateur | Valeur |
|---|---:|
| Dimension initiale | (200, 768) |
| Dimension après PCA | (200, 2) |
| Variance expliquée PCA 1 | 53.4850 % |
| Variance expliquée PCA 2 | 29.0663 % |
| Variance totale expliquée | 82.5513 % |

![PCA des 200 premières positions](img/positions_200.png)

[Visualisation interactive](positions_200.html)

Les 200 positions forment une trajectoire incurvée,
proche d'une ellipse ouverte. La progression des
couleurs suit l'ordre des positions, ce qui met en
évidence une organisation régulière des embeddings.

Les positions 0 et 1 présentent un comportement
particulier par rapport à la trajectoire principale.
Les positions élevées apparaissent plus rapprochées
dans la projection.

#### Comparaison des deux visualisations

| Nombre de positions | PCA 1 | PCA 2 | Variance totale |
|---|---:|---:|---:|
| 50 | 51.2715 % | 34.0806 % | 85.3520 % |
| 200 | 53.4850 % | 29.0663 % | 82.5513 % |

Avec 200 positions, la structure globale devient
plus visible. La variance totale expliquée diminue
légèrement de 2.80 points de pourcentage.

Ces observations suggèrent que GPT-2 apprend une
représentation structurée et progressive des positions.
Les positions voisines tendent à avoir des représentations
proches dans l'espace projeté, ce qui pourrait faciliter
l'exploitation de l'ordre des tokens.

Cependant, les deux PCA sont ajustées indépendamment.
Leurs coordonnées ne sont donc pas directement comparables.
Cette visualisation ne suffit pas non plus à démontrer
une représentation périodique ou une relation exacte
entre distance géométrique et distance positionnelle.


## Exercice 4

### 4.a. Probabilités conditionnelles

Phrase étudiée :

> Artificial intelligence is fascinating.

L'inférence est réalisée sur le GPU NVIDIA L4.

```text
Tokens: ['Art', 'ificial', 'Ġintelligence', 'Ġis', 'Ġfascinating', '.']
Token IDs: [8001, 9542, 4430, 318, 13899, 13]
Number of tokens: 6
Logits shape: torch.Size([1, 6, 50257])
```

| Position | Token décodé | ID | Probabilité |
|---:|---|---:|---:|
| 1 | ificial | 9542 | 1.919736e-05 |
| 2 | intelligence | 4430 | 1.504510e-01 |
| 3 | is | 318 | 1.954550e-01 |
| 4 | fascinating | 13899 | 6.504257e-04 |
| 5 | . | 13 | 1.773296e-01 |

GPT-2 est un modèle autorégressif. Les logits produits
à la position t-1 représentent la distribution du
prochain token, conditionnée par les tokens précédents.

Pour calculer la probabilité du token situé à la
position t, nous utilisons donc les logits de la
position t-1 et sélectionnons son identifiant.

Le premier token sert de contexte initial et sa
probabilité n'est pas calculée dans cette expérience.

Le token ificial possède une probabilité particulièrement
faible, car le contexte initial Art est ambigu.
Le token fascinating possède également une faible
probabilité parmi les nombreuses continuations possibles.

La somme des probabilités sur le vocabulaire est égale
à 1, ce qui confirme la normalisation par Softmax.


### 4.b. Log-probabilité et perplexité

Résultats de l'exécution :

```text
Number of predicted tokens: 5
Total log-probability: -23.454909
Average negative log-probability: 4.690982
Perplexity: 108.960106
Model loss: 4.690982
Perplexity from model loss: 108.960111
Verification successful: True
```

La log-probabilité totale correspond à la somme des
logarithmes naturels des probabilités conditionnelles
des tokens observés. L'utilisation de log_softmax permet
d'éviter les problèmes numériques liés à la multiplication
de probabilités très faibles.

La perplexité est obtenue en calculant l'exponentielle
de la log-vraisemblance négative moyenne.

Une faible perplexité indique que les tokens de la
séquence sont relativement prévisibles pour le modèle.
Une perplexité élevée traduit une plus grande difficulté
à prédire les tokens effectivement observés.

La comparaison avec la fonction de perte interne de
GPT-2 confirme la validité de notre implémentation.

### 4.c. Comparaison des phrases anglaises

| Phrase | Tokens | Log-probabilité | Perplexité |
|---|---:|---:|---:|
| Artificial intelligence is fascinating. | 6 | -23.454909 | 108.960106 |
| Artificial fascinating intelligence is. | 6 | -42.164625 | 4595.923682 |

La phrase grammaticalement incorrecte présente une
perplexité environ 42.18 fois supérieure à celle de
la phrase correcte.

Les deux phrases contiennent les mêmes tokens, mais
leur ordre est différent. GPT-2 attribue une probabilité
plus élevée aux séquences respectant les régularités
syntaxiques et linguistiques apprises pendant son
pré-entraînement.

Le modèle est donc sensible à l'ordre des tokens et
au contexte, et non uniquement à leur présence.

Cependant, la perplexité ne constitue pas à elle seule
une mesure absolue de la grammaticalité.

### 4.d. Comparaison avec une phrase française

Phrase étudiée :

> L'intelligence artificielle est fascinante.

Résultats :

```text
Number of tokens: 11
Log-probability: -59.481446
Perplexity: 383.041984
```

La perplexité de la phrase française est environ
3.52 fois supérieure à celle de la phrase anglaise
correcte, mais reste inférieure à celle de la phrase
anglaise incorrecte.

Cette différence peut notamment s'expliquer par la
prédominance de l'anglais dans les données utilisées
pour entraîner GPT-2.

Le tokenizer découpe également davantage les mots
français. La phrase française contient 11 tokens,
contre 6 pour son équivalent anglais.

Les résultats suggèrent une meilleure modélisation
de l'anglais. Toutefois, la comparaison entre langues
doit rester prudente, car leur segmentation en tokens
est différente.

### 4.e. Prédiction du prochain token

Préfixe utilisé :

> Artificial intelligence is

| Rang | Token décodé | ID | Probabilité |
|---:|---|---:|---:|
| 1 | ' a' | 257 | 0.1204496 |
| 2 | ' the' | 262 | 0.05254029 |
| 3 | ' not' | 407 | 0.04323693 |
| 4 | ' an' | 281 | 0.03092221 |
| 5 | ' now' | 783 | 0.02061860 |
| 6 | ' one' | 530 | 0.01890468 |
| 7 | ' also' | 635 | 0.01880298 |
| 8 | ' already' | 1541 | 0.01716163 |
| 9 | ' becoming' | 5033 | 0.01606183 |
| 10 | ' just' | 655 | 0.01422098 |

La proposition la plus probable est le token ' a',
avec une probabilité d'environ 12.04 %.

Les dix propositions sont cohérentes avec le contexte
et permettent plusieurs continuations grammaticalement
plausibles. Tous ces tokens contiennent un espace initial.
Aucun des dix candidats n'est uniquement un espace ou
un signe de ponctuation.

La probabilité cumulée des dix premiers tokens est
de 35.292 %. Le reste de la masse de probabilité est
réparti entre les autres tokens du vocabulaire.


## Exercice 5 

### 5.a. Initialisation et reproductibilité

Le modèle GPT-2 est chargé sur le GPU NVIDIA L4.
Le seed de référence est fixé à 42 avec torch.manual_seed
et torch.cuda.manual_seed_all.

Le seed permet de contrôler les opérations aléatoires,
notamment lors de la génération par sampling, afin
d'améliorer la reproductibilité des expériences.

Prompt utilisé :

> The future of artificial intelligence is

Le prompt contient 6 tokens.

### 5.b. Greedy Decoding

Paramètres :

| Paramètre | Valeur |
|---|---|
| max_length | 50 |
| do_sample | False |
| num_beams | 1 |

Texte généré :

```text
The future of artificial intelligence is uncertain.

"We're not sure what the future will look like," said Dr. Michael S. Schoenfeld, a professor of computer science at the University of California, Berkeley. "But we're not
```

| Exécution | Temps (s) | Nombre total de tokens |
|---|---:|---:|
| 1 | 2.9763 | 50 |
| 2 | 0.1940 | 50 |
| 3 | 0.1938 | 50 |

```text
All three generations identical: True
```

Les trois générations produisent exactement le même texte.
Le Greedy Decoding sélectionne systématiquement le token
le plus probable à chaque étape, sans tirage aléatoire.
Cette méthode est donc déterministe dans notre expérience.

La première exécution est plus lente, probablement en
raison des coûts d'initialisation des opérations CUDA.
Les deux suivantes prennent en moyenne 0.1939 seconde.

Le texte est grammaticalement cohérent, mais sa dernière
phrase est incomplète à cause de la limite de 50 tokens.
Les informations générées ne sont pas nécessairement
factuellement exactes.

![Exécution du Greedy Decoding](img/greedy_5b.png)


### 5.c. Génération par Sampling

Paramètres expérimentaux :

| Paramètre | Valeur |
|---|---|
| max_length | 50 |
| do_sample | True |
| temperature | 0.7 |
| top_k | 50 |
| top_p | 0.95 |
| Seeds | 1, 2, 3, 4, 5 |

#### Résultat avec le seed 1

```text
The future of artificial intelligence is uncertain and it's important to keep in mind that AI may not always be the best solution for the human race.

The question is, what happens when you have more and more of the "better" AI that
```

#### Résultat avec le seed 3

```text
The future of artificial intelligence is not certain until it becomes a reality. The problem is not that it is not possible to design AI that is highly intelligent, but that it is not possible to design AI that is highly intelligent. We will be moving toward
```

#### Résultat avec le seed 4

```text
The future of artificial intelligence is still in its early days, but AI has already figured out how to do the same thing to humans. For example, we can create intelligent robots that can read the human heart.

But there are still a lot
```

#### Synthèse des générations

| Seed | Nombre total de tokens | Temps (s) |
|---:|---:|---:|
| 1 | 50 | 0.9133 |
| 2 | 50 | 0.2008 |
| 3 | 50 | 0.2012 |
| 4 | 50 | 0.2011 |
| 5 | 50 | 0.2014 |

Les cinq générations produisent cinq textes distincts.
Contrairement au Greedy Decoding, le Sampling sélectionne
les tokens par tirage aléatoire selon une distribution
de probabilités filtrée.

La température de 0.7 favorise les tokens les plus
probables tout en conservant une certaine diversité.
Top-k limite les candidats aux 50 tokens les plus
probables. Top-p applique un filtrage supplémentaire
selon un seuil de probabilité cumulée de 0.95.

Les textes obtenus présentent des thèmes et des
structures différents, avec une cohérence variable.

Le seed 3 présente une répétition importante :
"it is not possible to design AI that is highly intelligent".

Le Sampling améliore donc la diversité, mais ne garantit
ni l'absence de répétitions ni l'exactitude factuelle.


### 5.d. Influence de la pénalité de répétition

Les deux générations utilisent les mêmes paramètres :
seed 3, température 0.7, top-k 50, top-p 0.95
et une longueur maximale de 50 tokens.

#### Sans pénalité (repetition_penalty = 1.0)

```text
The future of artificial intelligence is not certain until it becomes a reality. The problem is not that it is not possible to design AI that is highly intelligent, but that it is not possible to design AI that is highly intelligent. We will be moving toward
```

#### Avec pénalité (repetition_penalty = 2.0)

```text
The future of artificial intelligence is not certain until it becomes a reality. The problem lies in the ability to solve problems that cannot be solved by computers alone, as well - which means we need more and better machines on our hands for things like data processing
```

| Pénalité | Temps (s) | Tokens |
|---:|---:|---:|
| 1.0 | 0.2044 | 50 |
| 2.0 | 0.2405 | 50 |

Sans pénalité, le modèle répète une proposition entière.
Avec une pénalité de 2.0, cette répétition disparaît
et le texte développe une nouvelle idée.

La pénalité réduit les scores des tokens déjà présents
dans la séquence. Elle favorise ainsi de nouvelles
continuations.

Cependant, une pénalité trop élevée peut également
empêcher certaines répétitions nécessaires à la
cohérence grammaticale. Elle ne garantit donc pas
systématiquement une meilleure qualité du texte.

### 5.e. Influence de la température

Les expériences utilisent le seed 3, top-k=50,
top-p=0.95 et une pénalité de répétition égale à 1.0.

#### Température = 0.1

```text
The future of artificial intelligence is uncertain, but it is a promising one.

"We're going to see a lot of new things coming out of the AI revolution," said Michael S. Schmidt, a professor of computer science at the University of
```

#### Température = 0.7

```text
The future of artificial intelligence is not certain until it becomes a reality. The problem is not that it is not possible to design AI that is highly intelligent, but that it is not possible to design AI that is highly intelligent. We will be moving toward
```

#### Température = 2.0

```text
The future of artificial intelligence is very real", says the mathematician. But, when it is combined with machine-learning machine interaction, that "will be much too much - it isn't the technology for which machines and intelligent robots come from; those tools
```

| Température | Temps (s) | Observation |
|---:|---:|---|
| 0.1 | 0.2024 | Texte relativement cohérent |
| 0.7 | 0.2016 | Répétition d'une proposition |
| 2.0 | 0.2007 | Cohérence syntaxique dégradée |

Une faible température concentre la distribution
sur les tokens les plus probables. La génération
se rapproche alors du Greedy Decoding.

Une température élevée rend la distribution moins
concentrée et favorise la sélection de tokens
moins probables.

Dans notre expérience, la température de 2.0 produit
des constructions moins naturelles et une ponctuation
moins cohérente.

Ces résultats illustrent le compromis entre diversité
et cohérence. Une température intermédiaire ne garantit
toutefois pas l'absence de répétitions.

### 5.f. Génération avec Beam Search

Paramètres :

| Paramètre | Valeur |
|---|---|
| max_length | 50 |
| num_beams | 5 |
| do_sample | False |
| early_stopping | True |

Texte généré :

```text
The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

The future of artificial intelligence is in the hands of
```

Le Beam Search conserve plusieurs séquences candidates
à chaque étape de génération afin de rechercher une
continuation ayant un meilleur score global.

Contrairement au Greedy Decoding, il ne se limite pas
au meilleur choix local. Contrairement au Sampling,
il ne repose pas sur un tirage aléatoire.

Dans notre expérience, le Beam Search produit une
répétition importante d'une phrase entière.

Ce résultat montre qu'un score élevé selon le modèle
ne garantit pas nécessairement une meilleure qualité
rédactionnelle. Le Sampling produit des continuations
plus variées, tandis que le Greedy Decoding est moins
répétitif dans cet exemple.

### 5.g. Influence du nombre de beams sur les performances

Les expériences sont réalisées sur un GPU NVIDIA L4.

Pour chaque configuration, une génération d'échauffement
est effectuée avant trois générations chronométrées.
Le temps moyen et l'écart-type sont ensuite calculés.

Toutes les générations atteignent 50 tokens,
dont 6 tokens appartenant au prompt initial.

| Beams | Temps moyen (s) | Écart-type (s) | Ralentissement |
|---:|---:|---:|---:|
| 1 | 0.1918 | 0.0014 | 1.00x |
| 5 | 0.2226 | 0.0001 | 1.16x |
| 10 | 0.2295 | 0.0002 | 1.20x |
| 20 | 0.2366 | 0.0003 | 1.23x |

Le temps de génération augmente avec le nombre de
beams, car davantage de séquences candidates doivent
être évaluées et comparées à chaque étape.

Avec 20 beams, le temps moyen augmente d'environ
23.4 % par rapport au Greedy Decoding.

Cette augmentation reste modérée, probablement grâce
au traitement parallèle des candidats sur le GPU.

Les configurations à 5, 10 et 20 beams produisent
exactement le même texte. Dans cette expérience,
augmenter le nombre de beams n'améliore donc pas
la qualité de la génération.

Ces mesures dépendent du matériel utilisé, du modèle,
de la longueur des séquences et des paramètres
de génération.

