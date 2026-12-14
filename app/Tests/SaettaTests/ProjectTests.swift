import Foundation
import Testing
@testable import Saetta

@MainActor
struct ProjectTests {
    let a = TabRef.agent(UUID()), b = TabRef.agent(UUID()), c = TabRef.agent(UUID())

    @Test func addPutsTheTabAfterTheSelectedOneAndShowsIt() {
        let p = Project(folder: URL(filePath: "/tmp/x"))
        p.add(a); p.add(b)
        p.show(a)
        p.add(c)
        #expect(p.panes[0].tabs == [a, c, b])
        #expect(p.panes[0].current == c)
    }

    @Test func splitRightMovesTheTabToANewPaneOnTheRight() {
        let p = Project(folder: URL(filePath: "/tmp/x"))
        p.add(a); p.add(b)
        let right = p.splitRight(b)
        #expect(p.panes.count == 2)
        #expect(p.panes[1] === right)
        #expect(p.panes[0].tabs == [a])
        #expect(right.tabs == [b])
        #expect(p.focusedPane == right.id)
    }

    @Test func splittingALoneTabLeavesItAndOpensAnEmptyPane() {
        let p = Project(folder: URL(filePath: "/tmp/x"))
        p.add(a)
        let right = p.splitRight(a)
        #expect(p.panes[0].tabs == [a])
        #expect(right.tabs.isEmpty)
    }

    @Test func removingTheLastTabOfAPaneClosesIt() {
        let p = Project(folder: URL(filePath: "/tmp/x"))
        p.add(a); p.add(b)
        p.splitRight(b)
        p.remove(b)
        #expect(p.panes.count == 1)
        #expect(p.panes[0].tabs == [a])
    }

    @Test func closingAPaneMovesItsTabsToTheLeft() {
        let p = Project(folder: URL(filePath: "/tmp/x"))
        p.add(a); p.add(b); p.add(c)
        let right = p.splitRight(c)
        p.move(b, to: right)
        p.closePane(right)
        #expect(p.panes.count == 1)
        #expect(Set(p.panes[0].tabs) == [a, b, c])
    }

    @Test func replaceKeepsTheRestartedSessionsPlace() {
        let p = Project(folder: URL(filePath: "/tmp/x"))
        p.add(a); p.add(b); p.add(c)
        let n = TabRef.agent(UUID())
        #expect(p.replace(b, with: n))
        #expect(p.panes[0].tabs == [a, n, c])
    }

    @Test func narrowWindowsHideThePanelThenTheSidebar() {
        // one pane and the editor, sidebar 230, panel 340: room for all at 1200, not at 1150
        let c = ProjectLayout.content(panes: 1, editor: true)
        #expect(c == 600)
        #expect(ProjectLayout.panelFits(window: 1200, sidebar: 230, content: c, panel: 340))
        #expect(!ProjectLayout.panelFits(window: 1150, sidebar: 230, content: c, panel: 340))
        // the panel comes back at its own width, at least its minimum
        #expect(ProjectLayout.panelFits(window: 1070, sidebar: 230, content: c, panel: 100))
        #expect(!ProjectLayout.squeezed(window: 860, sidebar: 230, content: c))
        // a split: the sidebar too, at the window's minimum
        let two = ProjectLayout.content(panes: 2, editor: true)
        #expect(ProjectLayout.squeezed(window: 860, sidebar: 230, content: two))
        // shown anyway, two panes and the editor still fit at their floor
        #expect(860 - 230 >= 3 * ProjectLayout.floor)
    }
}
