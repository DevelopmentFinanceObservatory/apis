"""Names of the world's regions in the languages people search in (`REGIONS`).

resolvekit's geo modules store most regions in English only. Each line of `_TABLE` is a region:
its English name as the parser should read it, its other English names and adjective, then
after "|" its names in German, Spanish, French, Portuguese and Swahili. The names start from
Unicode CLDR's territory list, with the other everyday forms added.

Names that mean a country are left out: "África do Sul" and "Afrika Kusini" are South Africa. So
are "America" and "Amerika", which people also use for the United States, and groups with a
membership, such as the European Union.
"""

from __future__ import annotations

from dataclasses import dataclass

_TABLE = """
Africa: African | Afrika, África, Afrique
West Africa: Western Africa, West African, Western African | Westafrika, westafrikanische, westafrikanischen, westafrikanischer, África occidental, África del Oeste, Afrique occidentale, Afrique de l'Ouest, África do Oeste, Afrika Magharibi, Afrika ya Magharibi, Magharibi mwa Afrika
East Africa: Eastern Africa, East African, Eastern African | Ostafrika, ostafrikanische, ostafrikanischen, ostafrikanischer, África oriental, África del Este, Afrique orientale, Afrique de l'Est, África do Leste, Afrika Mashariki, Afrika ya Mashariki, Mashariki mwa Afrika
North Africa: Northern Africa, North African, Northern African | Nordafrika, nordafrikanische, nordafrikanischen, nordafrikanischer, África septentrional, África del Norte, Afrique septentrionale, Afrique du Nord, África Setentrional, África do Norte, Afrika Kaskazini, Afrika ya Kaskazini, Kaskazini mwa Afrika
Central Africa: Middle Africa, Central African | Zentralafrika, zentralafrikanische, zentralafrikanischen, zentralafrikanischer, África central, Afrique centrale, Afrika ya Kati, Afrika Kati, Kati mwa Afrika
Southern Africa: Southern African | Südliches Afrika, südlichen Afrika, África meridional, África austral, Afrique australe, Afrique méridionale, Afrika ya Kusini, Kusini mwa Afrika
Sub-Saharan Africa: Subsaharan Africa, Sub-Saharan African | Subsahara-Afrika, Sub-Sahara-Afrika, Afrika südlich der Sahara, África subsahariana, África Sub-sahariana, Afrique subsaharienne, Afrique sub-saharienne, África Subsaariana, Afrika ya Kusini mwa Jangwa la Sahara, Afrika Kusini mwa Jangwa la Sahara, Kusini mwa Jangwa la Sahara
Asia: Asian | Asien, Asie, Ásia
East Asia: Eastern Asia, East Asian, Eastern Asian | Ostasien, Asia oriental, Asia del Este, Asie orientale, Asie de l'Est, Ásia Oriental, Ásia do Leste, Asia Mashariki, Asia ya Mashariki, Mashariki mwa Asia
South Asia: Southern Asia, South Asian, Southern Asian | Südasien, Asia meridional, Asia del Sur, Asie méridionale, Asie du Sud, Ásia Meridional, Ásia do Sul, Asia Kusini, Asia ya Kusini, Kusini mwa Asia
Southeast Asia: South-East Asia, South-eastern Asia, Southeast Asian | Südostasien, Sudeste asiático, Sureste asiático, Asie du Sud-Est, Asia Kusini Mashariki, Asia ya Kusini Mashariki, Kusini Mashariki mwa Asia
Central Asia: Central Asian | Zentralasien, Asia central, Asie centrale, Ásia Central, Asia ya Kati, Asia Kati, Kati mwa Asia
Western Asia: West Asia, West Asian, Western Asian | Westasien, Asia occidental, Asia del Oeste, Asie occidentale, Asie de l'Ouest, Ásia Ocidental, Ásia do Oeste, Asia Magharibi, Asia ya Magharibi, Magharibi mwa Asia
Middle East: Middle Eastern | Naher Osten, Nahen Osten, Nahost, Oriente Medio, Oriente Próximo, Moyen-Orient, Proche-Orient, Oriente Médio, Médio Oriente, Mashariki ya Kati
Europe: European | Europa, Ulaya
Western Europe: West Europe, Western European, West European | Westeuropa, Europa occidental, Europa del Oeste, Europe occidentale, Europe de l'Ouest, Europa Ocidental, Europa do Oeste, Ulaya Magharibi, Ulaya ya Magharibi, Magharibi mwa Ulaya
Eastern Europe: East Europe, Eastern European, East European | Osteuropa, Europa oriental, Europa del Este, Europe orientale, Europe de l'Est, Europa do Leste, Ulaya Mashariki, Ulaya ya Mashariki, Mashariki mwa Ulaya
Northern Europe: North Europe, Northern European, North European | Nordeuropa, Europa septentrional, Europa del Norte, Europe septentrionale, Europe du Nord, Europa Setentrional, Europa do Norte, Ulaya Kaskazini, Ulaya ya Kaskazini, Kaskazini mwa Ulaya
Southern Europe: South Europe, Southern European, South European | Südeuropa, Europa meridional, Europa del Sur, Europa do Sul, Europe méridionale, Europe du Sud, Ulaya Kusini, Ulaya ya Kusini, Kusini mwa Ulaya
North America: Northern America, North American | Nordamerika, Nördliches Amerika, Norteamérica, América del Norte, Amérique du Nord, Amérique septentrionale, América do Norte, América Setentrional, Amerika Kaskazini, Amerika ya Kaskazini
Central America: Central American | Mittelamerika, Zentralamerika, Centroamérica, América Central, Amérique centrale, Amerika ya Kati, Amerika Kati
South America: South American | Südamerika, Sudamérica, América del Sur, Amérique du Sud, América do Sul, Amerika Kusini, Amerika ya Kusini
Latin America: Latin American, LAC | Lateinamerika, Latinoamérica, América Latina, Amérique latine, Amerika ya Kilatini, Amerika Kilatini
Caribbean: the Caribbean | Karibik, Caribe, Caraïbes, Antilles, Karibi, Karibiani, Karibea
Oceania | Ozeanien, Oceanía, Océanie
Melanesia | Melanesien, Mélanésie, Melanésia
Polynesia | Polynesien, Polinesia, Polynésie, Polinésia
"""


@dataclass(frozen=True, slots=True)
class Region:
    """A region's English name as the parser should read it, its other English forms, and its
    names in the other languages."""

    name: str
    english: tuple[str, ...]
    other: tuple[str, ...]


def _split(names: str) -> tuple[str, ...]:
    return tuple(name for part in names.split(",") if (name := part.strip()))


def _regions() -> tuple[Region, ...]:
    out = []
    for line in _TABLE.strip().splitlines():
        in_english, _, other = line.partition("|")
        name, _, forms = in_english.partition(":")
        out.append(Region(name=name.strip(), english=_split(forms), other=_split(other)))
    return tuple(out)


REGIONS = _regions()
