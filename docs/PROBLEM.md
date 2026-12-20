# The problem CHECKMATE works on

**A scan proves the item was picked. Nothing proves it went into the right customer's bag.**

In a quick-commerce dark store, one picker walks the aisles with a cart of bags and can pick
[more than one order at a time](https://www.sify.com/?p=3823). Every scan can be right while one
packet lands in the neighbour's bag. One slip then makes two bad orders: one customer is missing an
item, another has a stranger's. The store hears about it from an angry customer, with no proof of
what happened.

## Why it matters

| Fact | Source |
| --- | --- |
| Blinkit: 398.9 million orders in Jul-Sep 2026; net order value Rs 525 | [MediaNama](https://www.medianama.com/2026/10/223-eternal-125-crore-profit-q2fy27/) |
| Blinkit's adjusted EBITDA that quarter was Rs 184 crore, about **Rs 4.6 per order**; Instamart lost about Rs 69 per order (130.3 million orders) | computed from [JPV Finance](https://www.jpvfin.com/blog/eternal-vs-swiggy-results-compared), a secondary source |
| Supr Daily, a Swiggy subsidiary, estimated that up to **25% of its refunds were issued incorrectly**, mainly because delivery photos were poor or missing | [AWS case study](https://aws.amazon.com/solutions/case-studies/suprdaily-case-study/) |
| Grab calls missing or wrong items "one of the most commonly reported support problems in our app" and tracks a rate for it (MIWI) | [Grab](https://www.grab.com/inside-grab/stories/how-we-taught-llms-to-solve-the-missing-muffins-mystery/) |
| Picnic, a Dutch online grocer, lists "items that landed in the wrong bag" as a use for cameras in its warehouses | [Picnic](https://jobs.picnic.app/blogs/adding-eyes-to-picnics-automated-warehouses) |
| Nearly half of Indian online shoppers surveyed got at least one wrong product in a year (all e-commerce, self-reported) | [LocalCircles via Moneylife](https://moneylife.in/article/48-percentage-of-online-shoppers-got-stuck-with-a-wrong-product-localcircles/76116.html) |

At Rs 4.6 of profit per order, **one mistake that costs Rs 100 wipes out the profit of about 22
orders.**

## How big could the loss be? (an estimate, not a reported figure)

No Indian platform publishes its wrong-item rate or what it costs. The rate and the cost per mistake
below are assumptions; only the order volume (529 million a quarter, Blinkit plus Instamart) is
reported.

| Assumed share of wrong orders | Wrong orders a day | At Rs 100 each, per year | At Rs 250 each, per year |
| --- | ---: | ---: | ---: |
| 0.25% | 14,000 | Rs 53 crore | Rs 132 crore |
| 0.5% | 29,000 | Rs 106 crore | Rs 265 crore |
| 1% | 58,000 | Rs 212 crore | Rs 529 crore |

Per Blinkit store (about 1,580 orders a day), 0.5% at Rs 100 is about Rs 24,000 a month. That is the
ceiling for what the fix is worth there: CHECKMATE can only prevent the share of mistakes that happen
at packing, and nobody has published that share.

## What exists already

- **Scan-to-verify** confirms that a barcode was scanned, not where the item went.
- **Packing video** ([Unicommerce UniCapture](https://unicommerce.com/products/unicapture-video-management-solution/),
  EasyEcom) records evidence for claims; a person still watches it.
- **AI packing checks** ([Rabot](https://rabot.us/order-fulfillment-verification/), US) verify items
  at the pack station before sealing. The idea is not new. What CHECKMATE adds is a working, openly
  measured prototype of the multi-order case: which bag, was it fixed, and proof of both.

## What CHECKMATE does and does not do today

It catches an item put in the wrong one of two open boxes, an unscanned extra, and an item still
missing at the end, and it confirms the correction. On its one locked test it caught 3/3 wrong
placements and decided 28/31 items correctly ([results](REAL_RESULTS.md)).

Not shown yet: more than one station, deep or closed bags, more than 7 products, a real scanner, or
anything after packing (shelf, rider, doorstep).

## Where else it fits

Any place where one person fills several orders at once: e-commerce sorting walls, meal kits, kitchen
counters, spare-parts kits. Pharmacies feel it most per mistake: a [review of US studies](https://pmc.ncbi.nlm.nih.gov/articles/PMC6173242)
puts community dispensing errors at about 1.5%. But look-alike strips, strength and dosage need
close-up reading and clinical validation, so that is a later market, not the first one.
