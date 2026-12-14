# Indiai madárfajok osztályozása konvolúciós neurális hálóval

Gépi tanulás a gyakorlatban – projektmunka. A modell egy képről megmondja, hogy a 25 faj közül melyik madár látható rajta.

## Adathalmaz
[Indian Birds Species Image Classification](https://www.kaggle.com/datasets/ichhadhari/indian-birds) (Kaggle): 25 faj, fajonként 1500 kép.

 Rész                        Képek száma 

Tanító (outlierszűrés után)  21 905 
Validációs                   7 500 
Teszt                        7 500 

A teszthalmazt a train mappa 25%-ából választottam le, fajonként azonos arányban (`random_state=42`).

## Előfeldolgozás
- Vizualizáció: képek száma fajonként, mintaképek, fényerő és kontraszt eloszlása
- Outlierszűrés IQR-szabállyal, fényerő és kontraszt alapján (595 kép), csak a tanítóadaton
- Átméretezés 128×128 pixelre, normalizálás 0–1 közé
- Augmentáció a tanítóadaton: forgatás, nagyítás, eltolás, tükrözés

## Modell (TensorFlow / Keras)
- 4 blokk: Conv2D (32, 64, 128, 256 szűrő) + BatchNormalization + MaxPooling
- GlobalAveragePooling
- Dense 256 + Dropout 0.4, Dense 128 + Dropout 0.3
- Kimenet: 25 neuron, softmax
- Adam optimalizáló, `sparse_categorical_crossentropy`
- EarlyStopping (`patience=7`) és ReduceLROnPlateau, legfeljebb 30 epoch

## Eredmények
A legjobb súlyok a 23. epochból származnak.
 Mutató                  Érték 

 Validációs pontosság    86,8% 
Teszt pontosság          88,1% 
Precision (macro átlag)  0,89 
Recall (macro átlag)     0,88 
F1 (macro átlag)         0,88

- Legjobban felismert faj: White-Breasted-Kingfisher (F1 = 0,97)
- Leggyengébb: Indian-Grey-Hornbill (F1 = 0,68, precision = 0,59): a modell több más fajt is ennek néz


## Futtatás
A notebook Kaggle-ön, GPU T4-gyel futott.

## Megjegyzés
A fejlesztéshez nagy nyelvi modell segítségét is használtam.