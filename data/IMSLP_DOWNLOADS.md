# IMSLP Download List (manual)

IMSLP's `robots.txt` disallows automated file downloads, so these PDFs need to be fetched **by hand** in a browser, then converted to MusicXML with OMR (`scripts/run_omr.py`).

**Instructions (Important for clean OMR!)**
1. Open each link and pick a **clean engraved edition** (avoid handwritten manuscripts or blurry/skewed scans).
2. Download the **SOLO CELLO PART ONLY** — **do NOT** download the full orchestral score or piano+cello score (single-staff cello parts convert 10× cleaner in OMR!).
3. Save the PDF into `data/raw/imslp_pdf/<work_id>/` using the `work_id` from the table below. Any filename works; multiple movements go in the same folder.
4. Once downloaded, run:
   ```bash
   .venv/bin/python scripts/run_omr.py
   .venv/bin/python scripts/prepare_data.py
   ```

---

## 1. Major Romantic & Classical Cello Concertos (Highest Priority for High Register & Drama)

| ✓ | work_id | Work (Download **Cello solo part** only!) | US PD basis |
|:-:|:--|:--|:--|
| [ ] | `dvorak_op104` | [Dvořák – Cello Concerto in B minor, Op. 104](https://imslp.org/wiki/Cello_Concerto,_Op.104_(Dvo%C5%99%C3%A1k,_Anton%C3%ADn)) *(you have a PDF in `~/Desktop/cello_music/`)* | d. 1904 |
| [ ] | `elgar_op85` | [Elgar – Cello Concerto in E minor, Op. 85](https://imslp.org/wiki/Cello_Concerto,_Op.85_(Elgar,_Edward)) | pub. 1919 (US PD) |
| [ ] | `schumann_op129` | [Schumann – Cello Concerto in A minor, Op. 129](https://imslp.org/wiki/Cello_Concerto,_Op.129_(Schumann,_Robert)) | d. 1856 |
| [ ] | `haydn_hob_viib1` | [Haydn – Cello Concerto No. 1 in C major, Hob.VIIb:1](https://imslp.org/wiki/Cello_Concerto_No.1_in_C_major,_Hob.VIIb:1_(Haydn,_Joseph)) | d. 1809 |
| [ ] | `haydn_hob_viib2` | [Haydn – Cello Concerto No. 2 in D major, Hob.VIIb:2](https://imslp.org/wiki/Cello_Concerto_No.2_in_D_major,_Hob.VIIb:2_(Haydn,_Joseph)) | d. 1809 |
| [ ] | `lalo_concerto` | [Lalo – Cello Concerto in D minor](https://imslp.org/wiki/Cello_Concerto_(Lalo,_%C3%89douard)) | d. 1892 |
| [ ] | `tchaikovsky_op33` | [Tchaikovsky – Variations on a Rococo Theme, Op. 33](https://imslp.org/wiki/Variations_on_a_Rococo_Theme,_Op.33_(Tchaikovsky,_Pyotr)) | d. 1893 |
| [ ] | `saint_saens_op33` | [Saint-Saëns – Cello Concerto No. 1 in A minor, Op. 33](https://imslp.org/wiki/Cello_Concerto_No.1,_Op.33_(Saint-Sa%C3%ABns,_Camille)) | d. 1921 |
| [ ] | `boccherini_g482` | [Boccherini – Cello Concerto in B-flat major, G. 482](https://imslp.org/wiki/Cello_Concerto_in_B-flat_major,_G.482_(Boccherini,_Luigi)) | d. 1805 |
| [ ] | `bruch_op47` | [Bruch – Kol Nidrei, Op. 47](https://imslp.org/wiki/Kol_Nidrei,_Op.47_(Bruch,_Max)) *(you have a PDF in `~/Desktop/cello_music/`)* | d. 1920 |

---

## 2. Major Romantic & Classical Cello Sonatas (Download **Cello part** only!)

| ✓ | work_id | Work | US PD basis |
|:-:|:--|:--|:--|
| [ ] | `brahms_op38` | [Brahms – Cello Sonata No. 1 in E minor, Op. 38](https://imslp.org/wiki/Cello_Sonata_No.1,_Op.38_(Brahms,_Johannes)) | d. 1897 |
| [ ] | `brahms_op99` | [Brahms – Cello Sonata No. 2 in F major, Op. 99](https://imslp.org/wiki/Cello_Sonata_No.2,_Op.99_(Brahms,_Johannes)) | d. 1897 |
| [ ] | `beethoven_op5` | [Beethoven – 2 Cello Sonatas, Op. 5 (No. 1 in F, No. 2 in G minor)](https://imslp.org/wiki/2_Cello_Sonatas,_Op.5_(Beethoven,_Ludwig_van)) | d. 1827 |
| [ ] | `beethoven_op102` | [Beethoven – 2 Cello Sonatas, Op. 102 (No. 4 in C, No. 5 in D)](https://imslp.org/wiki/2_Cello_Sonatas,_Op.102_(Beethoven,_Ludwig_van)) | d. 1827 |
| [ ] | `schubert_d821` | [Schubert – Arpeggione Sonata, D. 821](https://imslp.org/wiki/Arpeggione_Sonata,_D.821_(Schubert,_Franz)) | d. 1828 |
| [ ] | `rachmaninoff_op19` | [Rachmaninoff – Cello Sonata in G minor, Op. 19](https://imslp.org/wiki/Cello_Sonata,_Op.19_(Rachmaninoff,_Sergei)) | pub. 1902 (US PD) |
| [ ] | `debussy_l135` | [Debussy – Cello Sonata, L. 135](https://imslp.org/wiki/Cello_Sonata_(Debussy,_Claude)) | d. 1918 |
| [ ] | `chopin_op65` | [Chopin – Cello Sonata in G minor, Op. 65](https://imslp.org/wiki/Cello_Sonata,_Op.65_(Chopin,_Fr%C3%A9d%C3%A9ric)) | d. 1849 |
| [ ] | `grieg_op36` | [Grieg – Cello Sonata in A minor, Op. 36](https://imslp.org/wiki/Cello_Sonata,_Op.36_(Grieg,_Edvard)) | d. 1907 |
| [ ] | `franck_sonata` | [Franck – Sonata in A major (Cello version)](https://imslp.org/wiki/Violin_Sonata_(Franck,_C%C3%A9sar)) | d. 1890 |
| [ ] | `mendelssohn_op58` | [Mendelssohn – Cello Sonata No. 2 in D major, Op. 58](https://imslp.org/wiki/Cello_Sonata_No.2,_Op.58_(Mendelssohn,_Felix)) | d. 1847 |
| [ ] | `faure_op109` | [Fauré – Cello Sonata No. 1 in D minor, Op. 109](https://imslp.org/wiki/Cello_Sonata_No.1,_Op.109_(Faur%C3%A9,_Gabriel)) | d. 1924 |

---

## 3. Unaccompanied Solo Cello Etudes, Caprices & Suites (Best for Double Stops & Technique!)

| ✓ | work_id | Work | Pieces | US PD basis |
|:-:|:--|:--|:-:|:--|
| [ ] | `popper_op73` | [Popper – Hohe Schule des Violoncello-Spiels, Op. 73](https://imslp.org/wiki/Hohe_Schule_des_Violoncello-Spiels,_Op.73_(Popper,_David)) | 40 | d. 1913 |
| [ ] | `piatti_op25` | [Piatti – 12 Caprices, Op. 25](https://imslp.org/wiki/12_Caprices_for_Solo_Cello,_Op.25_(Piatti,_Alfredo_Carlo)) | 12 | d. 1901 |
| [ ] | `duport_21_etudes` | [Duport – 21 Etudes](https://imslp.org/wiki/21_Etudes_for_Cello_(Duport,_Jean-Louis)) | 21 | d. 1819 |
| [ ] | `dotzauer_113_etudes` | [Dotzauer – 113 Etudes](https://imslp.org/wiki/113_Etudes_for_Cello_(Dotzauer,_Friedrich)) | 113 | d. 1860 |
| [ ] | `grutzmacher_op38` | [Grützmacher – 24 Etudes, Op. 38](https://imslp.org/wiki/24_Etudes_for_Cello,_Op.38_(Gr%C3%BCtzmacher,_Friedrich)) | 24 | d. 1903 |
| [ ] | `franchomme_op7` | [Franchomme – 12 Caprices, Op. 7](https://imslp.org/wiki/12_Caprices_for_Cello,_Op.7_(Franchomme,_Auguste)) (1st cello only) | 12 | d. 1884 |
| [ ] | `franchomme_op35` | [Franchomme – 12 Etudes, Op. 35](https://imslp.org/wiki/12_Etudes_for_Cello,_Op.35_(Franchomme,_Auguste)) | 12 | d. 1884 |
| [ ] | `servais_op11` | [Servais – 6 Caprices, Op. 11](https://imslp.org/wiki/6_Caprices_for_Cello,_Op.11_(Servais,_Adrien-Fran%C3%A7ois)) | 6 | d. 1866 |
| [ ] | `reger_op131c` | [Reger – 3 Suites for Solo Cello, Op. 131c](https://imslp.org/wiki/3_Suites_for_Solo_Cello,_Op.131c_(Reger,_Max)) | ~10 mvts | d. 1916 |
| [ ] | `kodaly_op8` | [Kodály – Sonata for Solo Cello, Op. 8](https://imslp.org/wiki/Sonata_for_Solo_Cello,_Op.8_(Kod%C3%A1ly,_Zolt%C3%A1n)) | 3 mvts | pub. 1921 (US PD only) |
| [ ] | `hindemith_op25no3` | [Hindemith – Sonata, Op. 25 No. 3](https://imslp.org/wiki/Sonata_for_Cello_Solo,_Op.25_No.3_(Hindemith,_Paul)) | 5 mvts | pub. 1923 (US PD only) |
| [ ] | `ysaye_op28` | [Ysaÿe – Sonata, Op. 28](https://imslp.org/wiki/Sonata_for_Solo_Cello,_Op.28_(Ysa%C3%BFe,_Eug%C3%A8ne)) | 4 mvts | pub. 1924 (US PD only) |

> Rows marked "US PD" are public domain in the US (published before 1931) and recorded as `license: us-pd` in the manifest.
