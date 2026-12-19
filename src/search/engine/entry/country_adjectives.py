"""English adjective and people forms of the countries (`ADJECTIVES`, ISO3 to forms).

`entity_guard` counts a form written as whole words ("German aid", "Germans") as naming the
country. Each form is exact: no stem or prefix rule, so "Nigerian" names Nigeria only and
"Nigerien" Niger only. Each form sits under one country, the one it usually means: "Korean"
under South Korea, "Congolese" under the Democratic Republic of the Congo and "Dominican" under
the Dominican Republic, so the Republic of the Congo and Dominica have no forms.
"Central African" is the region's adjective, so the Central African Republic has none either.
"""

from __future__ import annotations

_TABLE = """
ABW: Aruban, Arubans
AFG: Afghan, Afghans
AGO: Angolan, Angolans
AIA: Anguillan, Anguillans
ALB: Albanian, Albanians
AND: Andorran, Andorrans
ARE: Emirati, Emiratis, Emirian, Emirians
ARG: Argentine, Argentines, Argentinian, Argentinians, Argentinean, Argentineans
ARM: Armenian, Armenians
ATG: Antiguan, Antiguans, Barbudan, Barbudans
AUS: Australian, Australians
AUT: Austrian, Austrians
AZE: Azerbaijani, Azerbaijanis, Azeri, Azeris
BDI: Burundian, Burundians
BEL: Belgian, Belgians
BEN: Beninese
BFA: Burkinabe, Burkinabes, Burkinabé
BGD: Bangladeshi, Bangladeshis
BGR: Bulgarian, Bulgarians
BHR: Bahraini, Bahrainis
BHS: Bahamian, Bahamians
BIH: Bosnian, Bosnians, Herzegovinian, Herzegovinians
BLR: Belarusian, Belarusians, Belorussian, Belorussians
BLZ: Belizean, Belizeans
BMU: Bermudian, Bermudians
BOL: Bolivian, Bolivians
BRA: Brazilian, Brazilians
BRB: Barbadian, Barbadians, Bajan, Bajans
BRN: Bruneian, Bruneians
BTN: Bhutanese
BWA: Botswanan, Botswanans, Motswana, Batswana
CAN: Canadian, Canadians
CHE: Swiss
CHL: Chilean, Chileans
CHN: Chinese
CIV: Ivorian, Ivorians, Ivoirian, Ivoirians
CMR: Cameroonian, Cameroonians
COD: Congolese
COK: Cook Islander, Cook Islanders
COL: Colombian, Colombians
COM: Comoran, Comorans, Comorian, Comorians
CPV: Cape Verdean, Cape Verdeans, Cabo Verdean, Cabo Verdeans
CRI: Costa Rican, Costa Ricans
CUB: Cuban, Cubans
CUW: Curacaoan, Curacaoans
CYM: Caymanian, Caymanians
CYP: Cypriot, Cypriots
CZE: Czech, Czechs
DEU: German, Germans
DJI: Djiboutian, Djiboutians
DNK: Danish, Dane, Danes
DOM: Dominican, Dominicans
DZA: Algerian, Algerians
ECU: Ecuadorian, Ecuadorians, Ecuadorean, Ecuadoreans
EGY: Egyptian, Egyptians
ERI: Eritrean, Eritreans
ESP: Spanish, Spaniard, Spaniards
EST: Estonian, Estonians
ETH: Ethiopian, Ethiopians
FIN: Finnish, Finn, Finns
FJI: Fijian, Fijians
FRA: French
FSM: Micronesian, Micronesians
GAB: Gabonese
GBR: British, Briton, Britons, Brit, Brits, Northern Irish
GEO: Georgian, Georgians
GHA: Ghanaian, Ghanaians
GIN: Guinean, Guineans
GMB: Gambian, Gambians
GNB: Bissau-Guinean, Bissau-Guineans
GNQ: Equatorial Guinean, Equatorial Guineans, Equatoguinean, Equatoguineans
GRC: Greek, Greeks
GRD: Grenadian, Grenadians
GTM: Guatemalan, Guatemalans
GUY: Guyanese
HKG: Hong Konger, Hong Kongers, Hongkonger, Hongkongers
HND: Honduran, Hondurans
HRV: Croatian, Croatians, Croat, Croats
HTI: Haitian, Haitians
HUN: Hungarian, Hungarians
IDN: Indonesian, Indonesians
IND: Indian, Indians
IRL: Irish
IRN: Iranian, Iranians
IRQ: Iraqi, Iraqis
ISL: Icelandic, Icelander, Icelanders
ISR: Israeli, Israelis
ITA: Italian, Italians
JAM: Jamaican, Jamaicans
JOR: Jordanian, Jordanians
JPN: Japanese
KAZ: Kazakh, Kazakhs, Kazakhstani, Kazakhstanis
KEN: Kenyan, Kenyans
KGZ: Kyrgyz, Kyrgyzstani, Kyrgyzstanis
KHM: Cambodian, Cambodians
KIR: I-Kiribati, Kiribati
KNA: Kittitian, Kittitians, Nevisian, Nevisians
KOR: South Korean, South Koreans, Korean, Koreans
KWT: Kuwaiti, Kuwaitis
LAO: Lao, Laotian, Laotians
LBN: Lebanese
LBR: Liberian, Liberians
LBY: Libyan, Libyans
LCA: Saint Lucian, Saint Lucians, St Lucian, St Lucians
LIE: Liechtensteiner, Liechtensteiners
LKA: Sri Lankan, Sri Lankans
LSO: Basotho, Mosotho
LTU: Lithuanian, Lithuanians
LUX: Luxembourgish, Luxembourger, Luxembourgers
LVA: Latvian, Latvians
MAC: Macanese
MAR: Moroccan, Moroccans
MCO: Monegasque, Monegasques
MDA: Moldovan, Moldovans
MDG: Malagasy
MDV: Maldivian, Maldivians
MEX: Mexican, Mexicans
MHL: Marshallese
MKD: Macedonian, Macedonians, North Macedonian, North Macedonians
MLI: Malian, Malians
MLT: Maltese
MMR: Burmese, Myanmarese
MNE: Montenegrin, Montenegrins
MNG: Mongolian, Mongolians, Mongol, Mongols
MOZ: Mozambican, Mozambicans
MRT: Mauritanian, Mauritanians
MSR: Montserratian, Montserratians
MUS: Mauritian, Mauritians
MWI: Malawian, Malawians
MYS: Malaysian, Malaysians
NAM: Namibian, Namibians
NCL: New Caledonian, New Caledonians
NER: Nigerien, Nigeriens
NGA: Nigerian, Nigerians
NIC: Nicaraguan, Nicaraguans
NIU: Niuean, Niueans
NLD: Dutch, Dutchman, Dutchmen, Netherlander, Netherlanders
NOR: Norwegian, Norwegians
NPL: Nepali, Nepalis, Nepalese
NRU: Nauruan, Nauruans
NZL: New Zealander, New Zealanders
OMN: Omani, Omanis
PAK: Pakistani, Pakistanis
PAN: Panamanian, Panamanians
PER: Peruvian, Peruvians
PHL: Filipino, Filipinos, Filipina, Filipinas, Philippine
PLW: Palauan, Palauans
PNG: Papua New Guinean, Papua New Guineans
POL: Polish, Pole, Poles
PRI: Puerto Rican, Puerto Ricans
PRK: North Korean, North Koreans
PRT: Portuguese
PRY: Paraguayan, Paraguayans
PSE: Palestinian, Palestinians
PYF: French Polynesian, French Polynesians
QAT: Qatari, Qataris
ROU: Romanian, Romanians
RUS: Russian, Russians
RWA: Rwandan, Rwandans
SAU: Saudi, Saudis, Saudi Arabian, Saudi Arabians
SDN: Sudanese
SEN: Senegalese
SGP: Singaporean, Singaporeans
SLB: Solomon Islander, Solomon Islanders
SLE: Sierra Leonean, Sierra Leoneans
SLV: Salvadoran, Salvadorans, Salvadorean, Salvadoreans
SMR: Sammarinese
SOM: Somali, Somalis
SRB: Serbian, Serbians, Serb, Serbs
SSD: South Sudanese
STP: Sao Tomean, Sao Tomeans, Santomean, Santomeans
SUR: Surinamese
SVK: Slovak, Slovaks, Slovakian, Slovakians
SVN: Slovenian, Slovenians, Slovene, Slovenes
SWE: Swedish, Swede, Swedes
SWZ: Swazi, Swazis
SXM: Sint Maartener, Sint Maarteners
SYC: Seychellois
SYR: Syrian, Syrians
TCD: Chadian, Chadians
TGO: Togolese
THA: Thai, Thais
TJK: Tajik, Tajiks, Tajikistani, Tajikistanis
TKM: Turkmen, Turkmens
TLS: Timorese
TON: Tongan, Tongans
TTO: Trinidadian, Trinidadians, Tobagonian, Tobagonians
TUN: Tunisian, Tunisians
TUR: Turkish, Turk, Turks
TUV: Tuvaluan, Tuvaluans
TWN: Taiwanese
TZA: Tanzanian, Tanzanians
UGA: Ugandan, Ugandans
UKR: Ukrainian, Ukrainians
URY: Uruguayan, Uruguayans
USA: American, Americans
UZB: Uzbek, Uzbeks, Uzbekistani, Uzbekistanis
VAT: Vatican
VCT: Vincentian, Vincentians
VEN: Venezuelan, Venezuelans
VGB: British Virgin Islander, British Virgin Islanders
VIR: US Virgin Islander, US Virgin Islanders
VNM: Vietnamese
VUT: Ni-Vanuatu, Vanuatuan, Vanuatuans
WSM: Samoan, Samoans
XKX: Kosovar, Kosovars, Kosovan, Kosovans
YEM: Yemeni, Yemenis
ZAF: South African, South Africans
ZMB: Zambian, Zambians
ZWE: Zimbabwean, Zimbabweans
"""


def _parse(table: str) -> dict[str, tuple[str, ...]]:
    rows = (line.partition(":") for line in table.strip().splitlines())
    return {
        iso3.strip(): tuple(form.strip() for form in forms.split(",")) for iso3, _, forms in rows
    }


ADJECTIVES = _parse(_TABLE)
