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
}
