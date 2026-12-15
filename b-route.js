// Keep explicit history links; old bookmarks now open the daily dashboard.
if (new URLSearchParams(location.search).get('view') !== 'history') {
  location.replace('./swing.html?v=8');
}
