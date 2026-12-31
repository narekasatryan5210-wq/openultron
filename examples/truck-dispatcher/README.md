# Truck load dispatcher

A dispatch board and trailer load planner in one HTML file. Open `index.html` in a
browser; there is nothing to install or build. Data is saved in that browser's local
storage. When the page is hosted as a Claude artifact with the `db` capability, it
uses that shared database instead.

- **Board:** a week of loads per truck, drag to assign, warnings for conflicts
- **Trailer:** packs freight by delivery order and estimates axle weights
- **Loads / Fleet:** search and edit loads, trucks and drivers

Units are inches, pounds and miles. City distances are straight-line plus 18%, and
axle weights use typical empty weights, so treat both as estimates.
